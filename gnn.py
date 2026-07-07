'''
© 2026 Nokia
Licensed under the BSD 3-Clause License
SPDX-License-Identifier: BSD-3-Clause
'''

import torch
import pytorch_lightning as pl
import torch.nn.functional as F
import scipy.io as sio
from torch_geometric.loader import DataLoader
from torch_geometric.nn import HeteroConv, Linear, LayerNorm, TransformerConv
from utils import get_energy_efficiency



# %% Data module
class GNNDataModule(pl.LightningDataModule):


    def __init__(self, dataset_name, train_batch_size, val_batch_size,
                 test_batch_size, num_workers=0,
                 overfitting_test_n_batches=None):
        super().__init__()
        self.train_batch_size       = train_batch_size
        self.val_batch_size         = val_batch_size
        self.test_batch_size        = test_batch_size
        self.dataset_name           = dataset_name
        self.num_workers            = num_workers
        _, self.files_split_dict    = \
            torch.load(self.dataset_name, weights_only=False)
        self.filenames              = list(self.files_split_dict.keys())

        self.overfitting_test       = overfitting_test_n_batches
        if self.overfitting_test is not None and self.overfitting_test > 0:
            print(f"!!! Overfitting test mode: using only "
                  f"{self.overfitting_test} batches for training "
                  f"({self.overfitting_test*train_batch_size} samples)!!!")


    def setup(self, stage=None):

        self.dataset, files_split_dict = \
            torch.load(self.dataset_name, weights_only=False)
        self.train_set  = []
        self.val_set    = []
        self.test_set   = []

        for file_name in files_split_dict.keys():
            tmp_data    = self.dataset[file_name]
            split       = files_split_dict[file_name]
            if stage in (None, 'fit', 'validate'):
                self.train_set.extend(tmp_data[:int(split[0]*len(tmp_data))])
                self.val_set.append(
                    tmp_data[int(split[0]*len(tmp_data)):
                             int((split[0] + split[1])*len(tmp_data))])
            if stage in (None, 'test'):
                self.test_set.append(
                    tmp_data[int((split[0] + split[1])*len(tmp_data)):
                             int((split[0] + split[1] + split[2])
                                *len(tmp_data))])


    def train_dataloader(self):

        if self.overfitting_test is not None and self.overfitting_test > 0:
            overfit_samples = self.overfitting_test*self.train_batch_size
            return DataLoader(self.train_set[:overfit_samples],
                              batch_size=self.train_batch_size,
                              shuffle=True, num_workers=self.num_workers)

        return DataLoader(self.train_set, batch_size=self.train_batch_size,
                          shuffle=True, num_workers=self.num_workers)


    def val_dataloader(self):

        return [DataLoader(elem, batch_size=self.val_batch_size,
                           shuffle=False, num_workers=self.num_workers)
                for elem in self.val_set]


    def test_dataloader(self):

        return [DataLoader(elem, batch_size=self.test_batch_size,
                           shuffle=False, num_workers=self.num_workers)
                for elem in self.test_set]



# %% GNN modules
class CoreGNNHeteroModule(pl.LightningModule):


    def __init__(self, train_batch_size, val_batch_size, test_batch_size,
                 files_dict, lr, hc, heads, max_epochs, **kwargs):

        super().__init__()
        self.save_hyperparameters("train_batch_size", "val_batch_size",
                                  "test_batch_size", "files_dict",
                                  "lr", "hc", "heads")
        self.save_hyperparameters(kwargs)

        self.filenames          = []
        for filename in list(files_dict.keys()):
            self.filenames.append(filename)

        self.batch_size         = train_batch_size
        self.train_batch_size   = train_batch_size
        self.val_batch_size     = val_batch_size
        self.test_batch_size    = test_batch_size
        self.lr                 = lr
        self.heads              = heads
        self.hc                 = hc
        self.max_epochs         = max_epochs

        self.val_step_accuracy  = [[] for x in range(len(self.filenames))]
        self.val_step_violation = [[] for x in range(len(self.filenames))]
        self.test_yu_hat        = [[] for _ in self.filenames]
        self.test_yu            = [[] for _ in self.filenames]
        self.test_yd_hat        = [[] for _ in self.filenames]
        self.test_yd            = [[] for _ in self.filenames]
        self.test_EE_hat        = [[] for _ in self.filenames]
        self.test_EE            = [[] for _ in self.filenames]
        self.test_SINR_hat      = [[] for _ in self.filenames]
        self.test_SINR          = [[] for _ in self.filenames]
        self.test_Rd_hat        = [[] for _ in self.filenames]
        self.test_Rd            = [[] for _ in self.filenames]
        self.test_Ru_hat        = [[] for _ in self.filenames]
        self.test_Ru            = [[] for _ in self.filenames]

        # Weighted loss
        self.alpha              = 0             # fixed

        # Augmented Lagrangian: dual variable \lambda (updated) and
        # penalty factor \rho (hyperparameter)
        self.beta               = 1
        self.rho                = 0.1  # initial penalty
        self.rho_max            = 10.0
        self.lambda_Ru          = torch.tensor(0.0, device=self.device)
        self.warmup_epochs      = int(0.25*self.max_epochs)
        self.rho_growth         = 1.5


    def common_step(self, batch):

        # Predictions
        out_dict    = self(batch)
        yu_hat      = out_dict['usr_power']
        yd_hat      = out_dict['dev_power']

        # Labels/targets
        yu          = batch['usr_power'].y
        yd          = batch['dev_power'].y

        return yu_hat, yd_hat, yu, yd


    def training_step(self, batch, batch_idx):

        # Forward pass
        minimum         = False
        yu_hat, yd_hat, \
            yu, yd      = self.common_step(batch)
        EE_hat, EE, _, _, _, _, Ru_hat, _ \
                        = get_energy_efficiency(batch, yu_hat, yd_hat, minimum)

        # Normalize + log-transform power coefficients
        Pu_max          = batch['devAP_link'].P_u_max
        Pd_max          = batch['devAP_link'].P_d_max
        eps             = 1e-6

        yu_n            = yu/Pu_max
        yd_n            = yd/Pd_max
        yu_hat_n        = yu_hat/Pu_max
        yd_hat_n        = yd_hat/Pd_max

        y               = torch.cat([yu_n, yd_n], dim=0)
        y_hat           = torch.cat([yu_hat_n, yd_hat_n], dim=0)

        log_y           = torch.log(y + eps)
        log_y_hat       = torch.log(y_hat + eps)

        # Power loss: LMSE (main)
        loss_power      = torch.mean((log_y_hat - log_y)**2)
        acc_power       = 1 - torch.mean(torch.abs(log_y_hat - log_y))

        # EE loss: relative MSE (auxiliary)
        EE_rel_err      = (EE_hat - EE)/(EE + eps)
        loss_EE         = torch.mean(EE_rel_err**2)
        acc_EE          = 1 - torch.mean(torch.abs(EE_rel_err))

        # Base objective (fixed a)
        base_loss       = self.alpha*loss_power + (1 - self.alpha)*loss_EE
        base_acc        = acc_EE

        # Constraint residuals (per-device, normalized)
        Ru_min          = 1.0  # Mbps

        g_Ru            = torch.relu(Ru_min - Ru_hat)
        g_Ru_norm       = g_Ru/Ru_min

        Ru_violation    = g_Ru_norm.mean()

        # Augmented Lagrangian
        aug_L           = (
            self.lambda_Ru*Ru_violation
            + 0.5*self.rho*Ru_violation**2
            )

        train_loss      = base_loss + self.beta*aug_L

        # Dual update (projected ascent, i.e., \lambda >= 0)
        with torch.no_grad():
            self.lambda_Ru = torch.clamp(
                self.lambda_Ru + self.rho*Ru_violation,
                min=0.0
            )

        # Adaptive \rho update (after warm-up)
        if self.current_epoch >= self.warmup_epochs:
            if Ru_violation > 0.05: # increase rho / focus on constraints
                self.rho = min(self.rho*self.rho_growth, self.rho_max)
            elif Ru_violation < 0.01: # relax rho / focus on objective
                self.rho = max(self.rho/1.2, 0.05)

        # Logging
        self.log("train_loss", train_loss,
                batch_size=self.train_batch_size, sync_dist=True)

        self.log("train_acc", base_acc, batch_size=self.train_batch_size,
                 prog_bar=True, sync_dist=True)

        self.log("Ru_violation", Ru_violation,
                 batch_size=self.train_batch_size, prog_bar=True,
                 sync_dist=True)

        self.log("rho", self.rho,
                batch_size=self.train_batch_size, sync_dist=True)

        return train_loss


    def validation_step(self, batch, batch_idx, dataloader_idx=0):

        minimum     = False
        yu_hat, yd_hat, \
            yu, yd  = self.common_step(batch)
        EE_hat, EE, _, _, _, _, Ru_hat, _ \
                    = get_energy_efficiency(batch, yu_hat, yd_hat, minimum)
        eps         = 1e-6
        alpha       = 0

        # Loss/accuracy w.r.t. power coefficients
        y_hat       = torch.cat([yu_hat, yd_hat], dim=0)
        y           = torch.cat([yu, yd], dim=0)
        loss        = F.mse_loss(y_hat, y, reduction='mean')
        acc         = 1 - torch.abs((y_hat - y)/(y + eps)).mean()

        # Loss/accuracy w.r.t. energy efficiency
        loss = torch.stack((loss, F.mse_loss(EE_hat, EE, reduction='mean')),
                           dim=0)
        val_loss = alpha*loss[0] + (1 - alpha)*loss[1]
        acc = torch.stack(
            (acc, 1 - torch.abs((EE_hat - EE)/(EE + eps)).mean()), dim=0)
        val_acc     = alpha*acc[0] + (1 - alpha)*acc[1]

        # Constraint residuals (per-device, normalized)
        Ru_min          = 1.0  # Mbps

        g_Ru            = torch.relu(Ru_min - Ru_hat)
        g_Ru_norm       = g_Ru/Ru_min

        Ru_violation    = g_Ru_norm.mean()

        # Logs
        self.log('val_acc_{}'.format(self.filenames[dataloader_idx]),
                val_acc, add_dataloader_idx=False,
                batch_size=self.val_batch_size, prog_bar=False, sync_dist=True)
        self.log('val_loss_{}'.format(self.filenames[dataloader_idx]),
                val_loss, add_dataloader_idx=False,
                batch_size=self.val_batch_size, prog_bar=False, sync_dist=True)
        self.log('Ru_violation_{}'.format(self.filenames[dataloader_idx]),
                Ru_violation, add_dataloader_idx=False,
                batch_size=self.val_batch_size, prog_bar=False, sync_dist=True)

        # Save the validation loss and violation on this dataset to be used
        # in the method on_validation_epoch_end()
        self.val_step_accuracy[dataloader_idx].append(val_acc)
        self.val_step_violation[dataloader_idx].append(Ru_violation)

        return val_loss


    # Log the average loss over all validation datasets (outputs of all
    # validation_step calls)
    def on_validation_epoch_end(self):

        # Accuracy
        flat_list       = []
        for idx in range(len(self.val_step_accuracy)):
            flat_list.extend(self.val_step_accuracy[idx])
            # Free memory
            self.val_step_accuracy[idx].clear()
        avg_acc        = sum(flat_list)/len(flat_list)
        self.log("hp_metric_1", avg_acc, prog_bar=True, sync_dist=True)

        # Violation
        flat_list       = []
        for idx in range(len(self.val_step_violation)):
            flat_list.extend(self.val_step_violation[idx])
            # Free memory
            self.val_step_violation[idx].clear()
        avg_violation   = sum(flat_list)/len(flat_list)
        self.log("hp_metric_2", avg_violation, prog_bar=True, sync_dist=True)


    def test_step(self, batch, batch_idx, dataloader_idx=0):

        minimum     = False # Always false (test are the saved results)
        yu_hat, yd_hat, \
            yu, yd  = self.common_step(batch)
        EE_hat, EE, SINR_hat, SINR, Rd_hat, Rd, Ru_hat, Ru \
                    = get_energy_efficiency(batch, yu_hat, yd_hat, minimum)
        eps         = 1e-6
        alpha       = 0

        # Loss/accuracy w.r.t. power coefficients
        y_hat       = torch.cat([yu_hat, yd_hat], dim=0)
        y           = torch.cat([yu, yd], dim=0)
        loss        = F.mse_loss(y_hat, y, reduction='mean')
        acc         = 1 - torch.abs((y_hat - y)/(y + eps)).mean()

        # Loss/accuracy w.r.t. energy efficiency
        loss        = torch.stack(
            (loss, F.mse_loss(EE_hat, EE, reduction='mean')), dim=0)
        test_loss   = alpha*loss[0] + (1 - alpha)*loss[1]
        acc         = torch.stack(
            (acc, 1 - torch.abs((EE_hat - EE)/(EE + eps)).mean()), dim=0)
        test_acc    = alpha*acc[0] + (1 - alpha)*acc[1]

        # Logs
        self.log('test_acc_{}'.format(self.filenames[dataloader_idx]),
                 test_acc, add_dataloader_idx=False,
                 batch_size=self.test_batch_size, prog_bar=False,
                 sync_dist=True)
        self.log('test_loss_{}'.format(self.filenames[dataloader_idx]),
                test_loss, add_dataloader_idx=False,
                batch_size=self.test_batch_size, prog_bar=False,
                sync_dist=True)

        # Save variables into separate dataloaders
        self.test_yu_hat[dataloader_idx].append(yu_hat.detach().cpu())
        self.test_yu[dataloader_idx].append(yu.detach().cpu())
        self.test_yd_hat[dataloader_idx].append(yd_hat.detach().cpu())
        self.test_yd[dataloader_idx].append(yd.detach().cpu())
        self.test_EE_hat[dataloader_idx].append(EE_hat.detach().cpu())
        self.test_EE[dataloader_idx].append(EE.detach().cpu())
        self.test_SINR_hat[dataloader_idx].append(SINR_hat.detach().cpu())
        self.test_SINR[dataloader_idx].append(SINR.detach().cpu())
        self.test_Rd_hat[dataloader_idx].append(Rd_hat.detach().cpu())
        self.test_Rd[dataloader_idx].append(Rd.detach().cpu())
        self.test_Ru_hat[dataloader_idx].append(Ru_hat.detach().cpu())
        self.test_Ru[dataloader_idx].append(Ru.detach().cpu())

        return test_loss


    def on_test_epoch_end(self):
        for idx, filename in enumerate(self.filenames):
            yu_hat   = torch.cat(self.test_yu_hat[idx], dim=0).numpy()
            yu       = torch.cat(self.test_yu[idx], dim=0).numpy()
            yd_hat   = torch.cat(self.test_yd_hat[idx], dim=0).numpy()
            yd       = torch.cat(self.test_yd[idx], dim=0).numpy()
            EE_hat   = torch.cat(self.test_EE_hat[idx], dim=0).numpy()
            EE       = torch.cat(self.test_EE[idx], dim=0).numpy()
            SINR_hat = torch.cat(self.test_SINR_hat[idx], dim=0).numpy()
            SINR     = torch.cat(self.test_SINR[idx], dim=0).numpy()
            Rd_hat   = torch.cat(self.test_Rd_hat[idx], dim=0).numpy()
            Rd       = torch.cat(self.test_Rd[idx], dim=0).numpy()
            Ru_hat   = torch.cat(self.test_Ru_hat[idx], dim=0).numpy()
            Ru       = torch.cat(self.test_Ru[idx], dim=0).numpy()

            if self.trainer.is_global_zero:
                sio.savemat(
                    f"Results_GNN_E2E_{filename}.mat",
                    {
                        "yu_hat": yu_hat,
                        "yu": yu,
                        "yd_hat": yd_hat,
                        "yd": yd,
                        "EE_hat": EE_hat,
                        "EE": EE,
                        "SINR_hat": SINR_hat,
                        "SINR": SINR,
                        "Rd_hat": Rd_hat,
                        "Rd": Rd,
                        "Ru_hat": Ru_hat,
                        "Ru": Ru,
                    }
                )


    def configure_optimizers(self):

        return torch.optim.AdamW(self.parameters(), lr=self.lr,
                                 weight_decay=1e-4)



# %% GNN layers
class GNNLayers(torch.nn.Module):


    def __init__(self, hc, heads):
        super().__init__()

        hc                      = hc
        heads                   = heads
        dropout                 = 0.0
        aggr                    = 'sum'
        num_layers              = len(hc)
        edge_feat_dim           = 4  # one-hot vector

        self.convs              = torch.nn.ModuleList()
        self.norms              = torch.nn.ModuleList()

        for i in range(num_layers - 1):
            in_channels         = hc[i]
            assert hc[i + 1] % heads == 0, \
                f"hc[{i + 1}]={hc[i + 1]} must be divisible by heads={heads}"
            out_channels        = int(hc[i + 1]/heads)

            conv = HeteroConv({
                # 1st edge type: Same AP shared by two users
                ('usrAP_link', 'sameAP', 'usrAP_link'):
                    TransformerConv(
                        in_channels, out_channels, edge_dim=edge_feat_dim,
                        heads=heads, dropout=dropout, root_weight=True
                    ),

                # 2nd edge type: Same AP shared by two devices
                ('devAP_link', 'sameAP', 'devAP_link'):
                    TransformerConv(
                        in_channels, out_channels, edge_dim=edge_feat_dim,
                        heads=heads, dropout=dropout, root_weight=True
                    ),

                # 3rd edge type: Same AP shared by a user and a device (two
                # terminals)
                # i) usr to dev
                ('usrAP_link', 'sameAP', 'devAP_link'):
                    TransformerConv(
                        in_channels, out_channels, edge_dim=edge_feat_dim,
                        heads=heads, dropout=dropout, root_weight=True
                    ),

                # ii) dev to usr
                ('devAP_link', 'sameAP', 'usrAP_link'):
                    TransformerConv(
                        in_channels, out_channels, edge_dim=edge_feat_dim,
                        heads=heads, dropout=dropout, root_weight=True
                    ),

                # 4th edge type: Same user shared by two APs
                ('usrAP_link', 'sameUsr', 'usrAP_link'):
                    TransformerConv(
                        in_channels, out_channels, edge_dim=edge_feat_dim,
                        heads=heads, dropout=dropout, root_weight=True
                    ),

                # 5th edge type: Same device shared by two APs
                ('devAP_link', 'sameDev', 'devAP_link'):
                    TransformerConv(
                        in_channels, out_channels, edge_dim=edge_feat_dim,
                        heads=heads, dropout=dropout, root_weight=True
                    ),

            }, aggr=aggr)

            self.convs.append(conv)

            norms               = torch.nn.ModuleDict({
                'usrAP_link': LayerNorm(hc[i + 1]),
                'devAP_link': LayerNorm(hc[i + 1]),
            })
            self.norms.append(norms)


    def reset_parameters(self):

        for conv, norm in zip(self.convs, self.norms):
            conv.reset_parameters()
            norm.reset_parameters()


    def forward(self, x_dict, edge_index_dict, edge_attr_dict, batch_dict):

        for conv, norm in zip(self.convs, self.norms):
            x_dict              = conv(x_dict, edge_index_dict, edge_attr_dict)
            for ntype, h in x_dict.items():
                h               = h.relu()
                h               = norm[ntype](h, batch_dict[ntype])
                x_dict[ntype]   = h

        return x_dict



# %% End-to-end GNN
class GNNEnd2EndPyG(CoreGNNHeteroModule):


    def __init__(self, train_batch_size, val_batch_size, test_batch_size,
                 files_dict, lr, hc, heads, max_epochs):

        files_dict              = files_dict
        super().__init__(train_batch_size, val_batch_size, test_batch_size,
                         files_dict, lr, hc, heads, max_epochs)
        self.train_batch_size   = train_batch_size
        self.val_batch_size     = val_batch_size

        self.gnn_layers         = GNNLayers(hc, heads)

        self.lins               = torch.nn.ModuleDict({
            'usrAP_link': Linear(hc[-1], 1),
            'devAP_link': Linear(hc[-1], 1),
        })


    def reset_parameters(self):
        self.gnn_layers.reset_parameters()

        for lin in self.lins.values():
            lin.reset_parameters()


    def forward(self, batch):

        if hasattr(batch['usrAP_link'], 'batch'):
            batch_usr   = batch['usrAP_link'].batch
        else:
            batch_usr   = None

        if hasattr(batch['devAP_link'], 'batch'):
            batch_dev   = batch['devAP_link'].batch
        else:
            batch_dev   = None
        batch_dict      = {'usrAP_link': batch_usr, 'devAP_link': batch_dev}

        x_dict          = batch.x_dict
        edge_index_dict = batch.edge_index_dict
        edge_attr_dict  = batch.edge_attr_dict

        x_dict          = self.gnn_layers(x_dict, edge_index_dict,
                                          edge_attr_dict, batch_dict)

        y_u             = self.lins['usrAP_link'](x_dict['usrAP_link'])
        y_d             = self.lins['devAP_link'](x_dict['devAP_link'])

        # Aggregation over APs
        usr_edges       = batch.edge_index_dict['usrAP_link', 'aggAP',
                                                'usr_power']
        dev_edges       = batch.edge_index_dict['devAP_link', 'aggAP',
                                                'dev_power']
        zeros_u         = torch.zeros_like(batch['usr_power'].y)
        zeros_d         = torch.zeros_like(batch['dev_power'].y)
        y_u             = torch.scatter_reduce(zeros_u, 0, usr_edges[1, :].unsqueeze(-1), y_u[usr_edges[0, :]], reduce="mean", include_self=False)
        y_d             = torch.scatter_reduce(zeros_d, 0, dev_edges[1, :].unsqueeze(-1), y_d[dev_edges[0, :]], reduce="mean", include_self=False)

        # Sigmoid
        P_u_max         = batch['devAP_link'].P_u_max[0]
        P_d_max         = batch['devAP_link'].P_d_max[0]
        out             = {
            'usr_power': P_u_max*torch.sigmoid(y_u),
            'dev_power': P_d_max*torch.sigmoid(y_d),
        }

        return out
