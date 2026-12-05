import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Module, Parameter, init
import pytorch_lightning as pl
from torch_geometric.nn import HeteroConv, GCNConv
from torch_geometric.utils import negative_sampling, to_torch_csr_tensor


class HeteroGraphAE(nn.Module):
    """Heterogeneous Graph Autoencoder.

    Jointly encodes three node types:
      - 'cell' : integrated across modalities via the existing cell-cell kNN
                 graphs (unchanged from the original design)
      - 'gene' : encoded via a gene-gene co-expression kNN graph (new). Each
                 gene's input feature is its own expression profile across all
                 cells (the transpose of the RNA matrix), following the same
                 node-feature convention used by MarsGT (OSU-BMBL/marsgt).
      - 'peak' : encoded via a peak-peak co-accessibility kNN graph (new),
                 with the analogous transposed-profile feature.

    The gene/peak branches do not share weights with the cell branch (different
    node types, different feature spaces). No prior-knowledge graph is used yet.
    """

    GENE_RELATION = ('gene', 'coexpr', 'gene')
    PEAK_RELATION = ('peak', 'coacc', 'peak')

    def __init__(self, in_channels, hidden_channels, latent_channels, modalities,
                 gene_in_channels, peak_in_channels, num_layers=2, **kwargs):
        super().__init__()

        self.num_layers = num_layers
        self.modalities = modalities

        # Multi-layer case: exponentially decrease from hidden_channels to close
        # to latent_channels. Shared by all three node types so their final
        # embeddings live in the same K-dim latent space.
        if num_layers == 1:
            self.hidden_dims = [hidden_channels]
        else:
            ratio = (hidden_channels / latent_channels) ** (1.0 / num_layers)
            self.hidden_dims = []
            current_dim = hidden_channels
            for i in range(num_layers):
                self.hidden_dims.append(int(current_dim))
                current_dim = current_dim / ratio

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        # First layer: in_channels (cell) / gene_in_channels / peak_in_channels -> hidden_dims[0]
        self.convs.append(HeteroConv({
            **{('cell', m, 'cell'): GCNConv(in_channels, self.hidden_dims[0]) for m in modalities},
            self.GENE_RELATION: GCNConv(gene_in_channels, self.hidden_dims[0]),
            self.PEAK_RELATION: GCNConv(peak_in_channels, self.hidden_dims[0]),
        }, aggr="sum"))
        self.bns.append(nn.ModuleDict({
            'cell': nn.BatchNorm1d(self.hidden_dims[0]),
            'gene': nn.BatchNorm1d(self.hidden_dims[0]),
            'peak': nn.BatchNorm1d(self.hidden_dims[0]),
        }))

        # Subsequent layers: hidden_dims[i-1] -> hidden_dims[i], same pattern for all node types
        for i in range(1, num_layers):
            self.convs.append(HeteroConv({
                **{('cell', m, 'cell'): GCNConv(self.hidden_dims[i-1], self.hidden_dims[i]) for m in modalities},
                self.GENE_RELATION: GCNConv(self.hidden_dims[i-1], self.hidden_dims[i]),
                self.PEAK_RELATION: GCNConv(self.hidden_dims[i-1], self.hidden_dims[i]),
            }, aggr="sum"))
            self.bns.append(nn.ModuleDict({
                'cell': nn.BatchNorm1d(self.hidden_dims[i]),
                'gene': nn.BatchNorm1d(self.hidden_dims[i]),
                'peak': nn.BatchNorm1d(self.hidden_dims[i]),
            }))

        # Final layer to the latent space, split in two: 'cell' needs aggr=None
        # (keeps per-modality latents separate for the attention fusion below);
        # gene/peak each have only one relation, so a normal aggregated
        # HeteroConv is enough and does not need attention fusion.
        self.z_conv_cell = HeteroConv({
            ('cell', m, 'cell'): GCNConv(self.hidden_dims[-1], latent_channels) for m in modalities
        }, aggr=None)
        self.z_conv_feat = HeteroConv({
            self.GENE_RELATION: GCNConv(self.hidden_dims[-1], latent_channels),
            self.PEAK_RELATION: GCNConv(self.hidden_dims[-1], latent_channels),
        }, aggr="sum")

        # Decoders for edge reconstruction: dot-product + Linear + Sigmoid,
        # same pattern as the original cell-cell decoder, one head per node type.
        self.decoder_dict = nn.ModuleDict({
            m: nn.Sequential(nn.Linear(latent_channels, 1), nn.Sigmoid()) for m in modalities
        })
        self.gene_decoder = nn.Sequential(nn.Linear(latent_channels, 1), nn.Sigmoid())
        self.peak_decoder = nn.Sequential(nn.Linear(latent_channels, 1), nn.Sigmoid())

        self.attention = Attention(latent_channels, latent_channels)

    def encode(self, data):
        """Encode cell/gene/peak graphs into latent representations."""
        x_dict = {
            'cell': data['cell'].x,
            'gene': data['gene'].x,
            'peak': data['peak'].x,
        }

        # The gene-gene / peak-peak graphs are static and can be large
        # (tens of thousands of nodes at k=10 neighbors each). Passed as a
        # dense [2, E] edge_index, GCNConv's default message-passing path
        # materializes an [E, hidden_dim] tensor per layer, which caused
        # CUDA OOM in practice (independent of the cell mini-batch size).
        # Converting to a sparse CSR adjacency makes PyG use the fused
        # message_and_aggregate path (torch.sparse.mm) instead, which never
        # builds that [E, hidden_dim] tensor. Only gene/peak edges are
        # converted; cell-cell edges stay dense since they are already small
        # (bounded by the sampled mini-batch via NeighborLoader).
        # Note: PyG's sparse convention expects the *transposed* adjacency
        # (row/col swapped relative to edge_index), hence `.flip(0)`.
        num_gene = x_dict['gene'].size(0)
        num_peak = x_dict['peak'].size(0)
        sparse_edge_index_dict = dict(data.edge_index_dict)
        sparse_edge_index_dict[self.GENE_RELATION] = to_torch_csr_tensor(
            data.edge_index_dict[self.GENE_RELATION].flip(0), size=(num_gene, num_gene)
        )
        sparse_edge_index_dict[self.PEAK_RELATION] = to_torch_csr_tensor(
            data.edge_index_dict[self.PEAK_RELATION].flip(0), size=(num_peak, num_peak)
        )

        for i in range(self.num_layers):
            x_dict = self.convs[i](x_dict, sparse_edge_index_dict)
            x_dict = {k: self.bns[i][k](x) for k, x in x_dict.items()}
            x_dict = {k: F.silu(x) for k, x in x_dict.items()}

        # cell latent: aggr=None keeps per-modality latents separate, fused by attention
        cell_edges = {('cell', m, 'cell'): data.edge_index_dict[('cell', m, 'cell')] for m in self.modalities}
        z_cell_dict = self.z_conv_cell({'cell': x_dict['cell']}, cell_edges)
        modality_embeddings = list(z_cell_dict['cell'].unbind(dim=1))
        z_cell, _ = self.attention(modality_embeddings)

        # gene/peak latent: single relation each, no attention fusion needed
        feat_edges = {
            self.GENE_RELATION: sparse_edge_index_dict[self.GENE_RELATION],
            self.PEAK_RELATION: sparse_edge_index_dict[self.PEAK_RELATION],
        }
        z_feat_dict = self.z_conv_feat({'gene': x_dict['gene'], 'peak': x_dict['peak']}, feat_edges)

        return {'cell': z_cell, 'gene': z_feat_dict['gene'], 'peak': z_feat_dict['peak']}

    def decode(self, z, edge_index):
        """Cell-cell edge decode (unchanged)."""
        z_src = z[edge_index[0]]
        z_dst = z[edge_index[1]]
        edge_product = z_src * z_dst
        predicted_edges = {}
        for m in self.modalities:
            predicted_edges[m] = self.decoder_dict[m](edge_product)
        return predicted_edges

    def decode_gene(self, z_gene, edge_index):
        """Gene-gene edge decode (new)."""
        edge_product = z_gene[edge_index[0]] * z_gene[edge_index[1]]
        return self.gene_decoder(edge_product)

    def decode_peak(self, z_peak, edge_index):
        """Peak-peak edge decode (new)."""
        edge_product = z_peak[edge_index[0]] * z_peak[edge_index[1]]
        return self.peak_decoder(edge_product)

    def forward(self, data):
        return self.encode(data)


class Attention(Module):
    """
    General Attention Fusion Module (Inspired by SpatialGlue), used for intra- or inter-modality fusion.
    """
    def __init__(self, in_feat, out_feat, dropout=0.0, act=F.relu):
        super(Attention, self).__init__()
        self.in_feat = in_feat
        self.out_feat = out_feat

        # Trainable parameters: W_omega and U_omega (used to compute attention weights)
        self.w_omega = Parameter(torch.FloatTensor(in_feat, out_feat))
        self.u_omega = Parameter(torch.FloatTensor(out_feat, 1))

        # Initialize parameters
        self.reset_parameters()

    def reset_parameters(self):
        # Use Xavier uniform initialization for stable training
        init.xavier_uniform_(self.w_omega)
        init.xavier_uniform_(self.u_omega)

    def forward(self, embeddings):
        # Stack modality embeddings: N*num_modalities*latent_channels.
        emb_stack = torch.stack(embeddings, dim=1)

        # Compute attention score V = tanh(E * W_omega)
        v = torch.tanh(torch.matmul(emb_stack, self.w_omega))
        # Compute vu = V * U_omega [N, 2, 1]
        vu = torch.matmul(v, self.u_omega)
        # Compute Softmax weights Alpha across modality dimension 1
        alpha = F.softmax(vu.squeeze(2) + 1e-6, dim=1)

        # Weighted Sum: emb_combined = sum(E * Alpha)
        emb_combined = torch.sum(emb_stack * alpha.unsqueeze(-1), dim=1)

        # Return the fused embedding and attention weights
        return emb_combined, alpha


class GraphAE(pl.LightningModule):
    """PyTorch Lightning module for training the Heterogeneous Graph Autoencoder."""

    def __init__(self, in_channels, hidden_channels, latent_channels, modalities,
                 num_layers, gene_in_channels, peak_in_channels, max_edges_per_step=None):
        super().__init__()
        self.save_hyperparameters(ignore=['modalities'])
        self.max_edges_per_step = max_edges_per_step

        self.model = HeteroGraphAE(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            latent_channels=latent_channels,
            modalities=modalities,
            gene_in_channels=gene_in_channels,
            peak_in_channels=peak_in_channels,
            num_layers=num_layers
        )

    def forward(self, data):
        return self.model(data)

    @staticmethod
    def _edge_recon_loss(z, pos_edge_index, decode_fn, max_edges_per_step=None):
        """Shared negative-sampling + BCE edge reconstruction (used by gene/peak branches).

        pos_edge_index is the *full* gene-gene / peak-peak edge set (it does
        not shrink with the cell mini-batch size), so for large graphs it is
        randomly subsampled down to max_edges_per_step positive edges before
        decoding. This bounds the [E, latent_channels] tensor built inside
        decode_fn and keeps memory use independent of the total edge count.
        An equal number of negative edges is sampled for the subset, matching
        the original full-batch positive/negative ratio of 1:1.
        """
        num_pos_total = pos_edge_index.size(1)
        if max_edges_per_step is not None and num_pos_total > max_edges_per_step:
            perm = torch.randperm(num_pos_total, device=pos_edge_index.device)[:max_edges_per_step]
            pos_edge_index = pos_edge_index[:, perm]

        neg_edge_index = negative_sampling(
            edge_index=pos_edge_index,
            num_nodes=z.size(0),
            num_neg_samples=pos_edge_index.size(1)
        )
        pos_pred = decode_fn(z, pos_edge_index)
        neg_pred = decode_fn(z, neg_edge_index)
        preds = torch.cat([pos_pred, neg_pred], dim=0)
        labels = torch.cat([torch.ones_like(pos_pred), torch.zeros_like(neg_pred)], dim=0)
        return F.binary_cross_entropy(preds, labels)

    def training_step(self, batch, batch_idx):
        # Obtain latent embeddings for all three node types.
        z_dict = self.model(batch)
        z_cell = z_dict['cell']

        total_recon_loss = 0.0
        branch_losses = {}

        # cell-cell edge reconstruction, per modality.
        for key, pos_edge_index in batch.edge_index_dict.items():
            if key[0] == 'cell' and key[2] == 'cell':
                modality = key[1]
                neg_edge_index = negative_sampling(
                    edge_index=pos_edge_index,
                    num_nodes=z_cell.size(0),
                    num_neg_samples=pos_edge_index.size(1)
                )
                pos_pred = self.model.decode(z_cell, pos_edge_index)[modality]
                neg_pred = self.model.decode(z_cell, neg_edge_index)[modality]
                preds = torch.cat([pos_pred, neg_pred], dim=0)
                labels = torch.cat([torch.ones_like(pos_pred), torch.zeros_like(neg_pred)], dim=0)
                modality_loss = F.binary_cross_entropy(preds, labels)
                branch_losses[modality] = modality_loss
                total_recon_loss += modality_loss

        # gene-gene edge reconstruction (edge-subsampled, see _edge_recon_loss).
        gene_loss = self._edge_recon_loss(
            z_dict['gene'], batch.edge_index_dict[self.model.GENE_RELATION], self.model.decode_gene,
            max_edges_per_step=self.max_edges_per_step
        )
        branch_losses['gene'] = gene_loss
        total_recon_loss += gene_loss

        # peak-peak edge reconstruction (edge-subsampled, see _edge_recon_loss).
        peak_loss = self._edge_recon_loss(
            z_dict['peak'], batch.edge_index_dict[self.model.PEAK_RELATION], self.model.decode_peak,
            max_edges_per_step=self.max_edges_per_step
        )
        branch_losses['peak'] = peak_loss
        total_recon_loss += peak_loss
        
        # total_recon_loss = modality_loss + gene_loss + peak_loss
        loss = total_recon_loss    
        batch_size = batch['cell'].x.size(0)
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=batch_size)
        for name, l in branch_losses.items():
            self.log(f"{name}_recon_loss", l, on_step=False, on_epoch=True, prog_bar=True, batch_size=batch_size)
        return loss
