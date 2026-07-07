'''
© 2026 Nokia
Licensed under the BSD 3-Clause License
SPDX-License-Identifier: BSD-3-Clause
'''

import torch
from gnn import GNNEnd2EndPyG
from gnn import GNNDataModule
import pytorch_lightning as pl



# %% MAIN
torch.multiprocessing.set_sharing_strategy('file_system')

pl.seed_everything(1, workers=True)

# Hyperparameters
max_epochs          = 100
train_batch_size    = 32
val_batch_size      = 32
test_batch_size     = 1
lr                  = 1e-4
hc                  = [1, 32, 32, 64, 64, 32, 32]
heads               = 4
dataset             = 'dataset_train.pt'
num_workers         = 10

# GNN data
dm                  = GNNDataModule(dataset, train_batch_size, val_batch_size,
                                    test_batch_size, num_workers=num_workers)

# GNN model
model               = GNNEnd2EndPyG(train_batch_size, val_batch_size,
                                        test_batch_size, dm.files_split_dict,
                                        lr, hc, heads, max_epochs)

# GNN training
checkpoint_callback = \
    pl.callbacks.ModelCheckpoint(monitor="train_loss", save_last=True,
                                 every_n_train_steps=10, save_top_k=1,
                                 save_on_train_epoch_end=True)

early_stop_callback = \
    pl.callbacks.EarlyStopping(monitor="hp_metric_1", patience=20, mode="max",
                               verbose=False, check_on_train_epoch_end=True)

trainer = pl.Trainer(max_epochs=max_epochs, accelerator='auto', devices=1,
                     gradient_clip_val=1.0, callbacks=[checkpoint_callback],
                     log_every_n_steps=10)
trainer.fit(model=model, datamodule=dm)
trainer.test(model, datamodule=dm)
