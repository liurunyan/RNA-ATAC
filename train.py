import os
import math
import random
import numpy as np
import torch
from torch_geometric.loader import NeighborLoader
from torch.utils.data.distributed import DistributedSampler
from pytorch_lightning import Trainer, LightningDataModule
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from config import Config, get_default_config
from model.model import GraphAE

def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class GraphAETrainer(GraphAE):
    """Extended Lightning module with optimizer configuration for training."""

    def __init__(self, in_channels, hidden_channels, latent_channels, modalities, num_layers,
                 gene_in_channels, peak_in_channels,
                 learning_rate, total_epochs, warmup_epochs=5, max_edges_per_step=None):
        super().__init__(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            latent_channels=latent_channels,
            modalities=modalities,
            num_layers=num_layers,
            gene_in_channels=gene_in_channels,
            peak_in_channels=peak_in_channels,
            max_edges_per_step=max_edges_per_step
        )
        self.learning_rate = learning_rate
        self.total_epochs = total_epochs
        self.warmup_epochs = warmup_epochs

    def on_train_epoch_start(self):
        # Advance the manually installed distributed sampler every epoch.
        datamodule = self.trainer.datamodule
        sampler = getattr(datamodule, "train_sampler", None)
        if sampler is not None:
            sampler.set_epoch(self.current_epoch)

    def on_train_start(self):
        print(
            f"pid={os.getpid()}, rank={self.global_rank}, "
            f"local_rank={self.local_rank}, model_device={self.device}, "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}",
            flush=True,
        )

    def configure_optimizers(self):
        """Configure optimizer and learning rate scheduler."""
        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)

        def lr_lambda(current_epoch):
            if current_epoch < self.warmup_epochs:
                return float(current_epoch) / float(max(1, self.warmup_epochs))
            else:
                progress = (current_epoch - self.warmup_epochs) / float(max(1, self.total_epochs - self.warmup_epochs))
                return 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'epoch',
                'frequency': 1,
            }
        }


def load_data(dataset_name: str, base_data_dir: str):
    """Load preprocessed heterogeneous graph data."""
    graph_path = os.path.join(base_data_dir, dataset_name, f"{dataset_name}_processed.pt")
    print(f"Loading data from: {graph_path}")
    # Always restore tensors to CPU, including files saved from CUDA.
    hetero_data = torch.load(graph_path, map_location="cpu", weights_only=False)
    print(f"Data loaded successfully. Number of cells: {hetero_data['cell'].x.size(0)}")
    return hetero_data


class AttachGenePeakSubgraphs:
    """Attach the original complete gene/peak subgraphs on CPU.

    Lightning transfers the resulting sampled batch to each rank's GPU.
    Full gene/peak subgraphs still contribute a fixed memory cost per batch.
    """

    def __init__(self, data):
        self.data = data

    def __call__(self, batch):
        for node_type in ("gene", "peak"):
            if node_type in self.data.node_types:
                batch[node_type].x = self.data[node_type].x
        for edge_type in self.data.edge_types:
            if edge_type[0] in ("gene", "peak"):
                batch[edge_type].edge_index = self.data[edge_type].edge_index
        return batch


def create_dataloader(hetero_data, modalities, batch_size=512, sampler=None):
    num_cells = hetero_data["cell"].x.size(0)
    cell_idx = torch.arange(num_cells, device="cpu")
    num_neighbors = {("cell", m, "cell"): [5, 5] for m in modalities}
    for edge_type in hetero_data.edge_types:
        num_neighbors.setdefault(edge_type, [0, 0])

    # Return an actual DataLoader, rather than hiding it in an iterable wrapper.
    return NeighborLoader(
        hetero_data,
        num_neighbors=num_neighbors,
        input_nodes=("cell", cell_idx),
        batch_size=batch_size,
        sampler=sampler,
        shuffle=sampler is None,
        num_workers=0,
        transform=AttachGenePeakSubgraphs(hetero_data),
    )


class GraphDataModule(LightningDataModule):
    def __init__(self, data, modalities, batch_size, seed):
        super().__init__()
        self.data = data
        self.modalities = modalities
        self.batch_size = batch_size
        self.seed = seed
        self.train_sampler = None

    def train_dataloader(self):
        # This runs after Lightning has initialized the distributed ranks.
        # Sampling is over positions in the complete cell seed list.
        cell_idx = torch.arange(self.data["cell"].x.size(0))
        self.train_sampler = DistributedSampler(
            cell_idx,
            num_replicas=self.trainer.world_size,
            rank=self.trainer.global_rank,
            shuffle=True,
            seed=self.seed,
            drop_last=False,
        )
        # DistributedSampler pads a few seeds if necessary so all ranks have
        # identical batch counts and DDP cannot hang on unequal step counts.
        return create_dataloader(
            self.data, self.modalities, self.batch_size, self.train_sampler
        )


def train_model(model, datamodule, n_epochs: int, checkpoint_dir: str, devices: int = None):
    """Train the model using PyTorch Lightning Trainer.

    devices: number of GPUs to use. If None, auto-detects from
    torch.cuda.device_count() (i.e. however many GPUs are actually visible
    to this process/rank, respecting CUDA_VISIBLE_DEVICES). Avoids hardcoding
    a count that may not match what Slurm actually granted on the node.
    """
    if devices is None:
        devices = torch.cuda.device_count()
        if devices == 0:
            raise RuntimeError(
                "No CUDA devices visible to this process. Check CUDA_VISIBLE_DEVICES "
                "and the Slurm GPU allocation (--gpus-per-node / --gres)."
            )
    print(f"Detected {devices} visible CUDA device(s); configuring Trainer(devices={devices}).")

    checkpoint_callback = ModelCheckpoint(
        monitor='train_loss',
        dirpath=checkpoint_dir,
        filename='graph_ae-{epoch:02d}-{train_loss:.2f}',
        save_top_k=1,
        mode='min'
    )

    early_stop_callback = EarlyStopping(
        monitor='train_loss',
        min_delta=0.001,
        patience=5,
        verbose=True,
        mode='min'
    )

    trainer = Trainer(
        max_epochs=n_epochs,
        accelerator="gpu",
        devices=devices,
        num_nodes=1,
        strategy="ddp",
        # Seeds are already partitioned by GraphDataModule.
        use_distributed_sampler=False,
        callbacks=[
            early_stop_callback,
            checkpoint_callback,
        ],
    )

    print(f"Starting training for {n_epochs} epochs...")
    trainer.fit(model, datamodule=datamodule)
    print("Training completed!")
    return trainer


def save_embeddings(model, hetero_data, dataset_name: str, output_dir: str):
    """Generate and save latent embeddings for cell, gene, and peak nodes."""
    os.makedirs(output_dir, exist_ok=True)

    # Full-graph inference is retained because the model implementation is
    # unavailable. Use CPU to avoid moving the complete graph onto one GPU.
    # This can be slow and requires enough host RAM for the full forward pass.
    model = model.to("cpu")
    model.eval()
    with torch.inference_mode():
        hetero_data = hetero_data.to("cpu")
        z_dict = model(hetero_data)

    # Save each node type's embedding separately (cell/gene/peak).
    for node_type, z in z_dict.items():
        embedding = z.detach().cpu().numpy()

        npy_path = os.path.join(output_dir, f"{dataset_name}_{node_type}_latent_embedding.npy")
        np.save(npy_path, embedding)

        pt_path = os.path.join(output_dir, f"{dataset_name}_{node_type}_latent_embedding.pt")
        torch.save(z.detach().cpu(), pt_path)

        print(f"{node_type} latent embedding shape: {embedding.shape}")
        print(f"Saved {node_type} embedding to: {npy_path}")
        print(f"Saved {node_type} embedding to: {pt_path}")

    return z_dict

def main():
    """Main training pipeline."""
    # Set random seed for reproducibility
    # Load configuration
    cfg = get_default_config()

    # Set random seed for reproducibility
    set_seed(cfg.training.seed)

    # Keep the complete graph on CPU; only sampled batches go to CUDA.
    hetero_data = load_data(cfg.data.dataset_name, cfg.data.base_data_dir)
    datamodule = GraphDataModule(
        hetero_data,
        cfg.data.modalities,
        cfg.data.batch_size,
        cfg.training.seed,
    )

    # Initialize model with optimizer configuration
    in_channels = hetero_data['cell'].x.size(1)
    gene_in_channels = hetero_data['gene'].x.size(1)
    peak_in_channels = hetero_data['peak'].x.size(1)
    model = GraphAETrainer(
        in_channels=in_channels,
        hidden_channels=cfg.model.hidden_channels,
        latent_channels=cfg.model.latent_channels,
        modalities=cfg.data.modalities,
        num_layers=cfg.model.num_layers,
        gene_in_channels=gene_in_channels,
        peak_in_channels=peak_in_channels,
        learning_rate=cfg.training.learning_rate,
        total_epochs=cfg.training.n_epochs,
        warmup_epochs=cfg.training.warmup_epochs,
        max_edges_per_step=cfg.model.max_edges_per_step
    )
    print("Model:", model)

    # Train model
    trainer = train_model(model, datamodule,  cfg.training.n_epochs, cfg.output.checkpoint_dir)

    # Save embeddings
    # srun executes main() in every rank; only rank zero may write outputs.
    if trainer.is_global_zero:
        save_embeddings(
            model, hetero_data, cfg.data.dataset_name, cfg.output.embedding_dir
        )
        print("\nTraining pipeline completed successfully!")


if __name__ == '__main__':
    main()



