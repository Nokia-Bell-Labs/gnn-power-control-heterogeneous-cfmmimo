'''
© 2026 Nokia
Licensed under the BSD 3-Clause License
SPDX-License-Identifier: BSD-3-Clause
'''

import numpy as np
import os
import sys
import torch
import yaml
from torch_geometric.data import HeteroData
from tqdm import tqdm



# %% Raw data
def parse_raw_data_file(data_path, apply_log=True):

    # Load raw data file
    raw_data    = np.load(data_path)
    list_A      = raw_data['A']         # User-AP association coeffs.
    list_B      = raw_data['B']         # Device-AP association coeffs.
    list_H      = raw_data['H']         # User LSF (large-scale fading) coeffs.
    list_G      = raw_data['G']         # Device LSF coeffs.
    list_P      = raw_data['P']         # User power coeffs. (OPC)
    list_Q      = raw_data['Q']         # Device power coeffs. (OPC)

    # Auxiliary variables (SINR_u and SINR_d)
    list_Delta  = raw_data['Delta']
    list_Ups    = raw_data['Upsilon']
    list_Kappa  = raw_data['Kappa']
    list_Vkappa = raw_data['Varkappa']
    list_Xi     = raw_data['Xi']
    list_Lambda = raw_data['Lambda']
    list_Nu     = raw_data['Nu']
    list_Eps    = raw_data['Epsilon']
    list_Veps   = raw_data['Varepsilon']
    list_Chi    = raw_data['Chi']

    # Parameters
    v           = raw_data['v']         # FBL scaling penalty factor
    mu          = raw_data['mu']        # PA inefficiency
    P_0         = raw_data['P_0']       # Static power
    psi         = raw_data['psi']       # BW factor
    N           = raw_data['N']         # Spreading gain
    P_u         = raw_data['P_u']       # Power budget users
    P_d         = raw_data['P_d']       # Power budget devices

    numSamples  = int(raw_data['numSamples'])
    M           = int(raw_data['M'])
    K_u         = int(raw_data['K_u'])
    K_d         = int(raw_data['K_d'])

    # Convert lists to torch objects
    X_u         = torch.zeros((numSamples, M*K_u, 1), dtype=torch.float)
    X_d         = torch.zeros((numSamples, M*K_d, 1), dtype=torch.float)
    Y_u         = torch.zeros((numSamples, K_u, 1), dtype=torch.float)
    Y_d         = torch.zeros((numSamples, K_d, 1), dtype=torch.float)
    Z_u         = torch.zeros((numSamples, K_u, M), dtype=torch.float)
    Z_d         = torch.zeros((numSamples, K_d, M), dtype=torch.float)

    Delta       = torch.zeros((numSamples, K_u, 1), dtype=torch.float)
    Upsilon     = torch.zeros((numSamples, K_u, 1), dtype=torch.float)
    Kappa       = torch.zeros((numSamples, K_u, K_u), dtype=torch.float)
    Vkappa      = torch.zeros((numSamples, K_u, K_d), dtype=torch.float)
    Xi          = torch.zeros((numSamples, K_u, 1), dtype=torch.float)

    Lambda      = torch.zeros((numSamples, K_d, 1), dtype=torch.float)
    Nu          = torch.zeros((numSamples, K_d, 1), dtype=torch.float)
    Epsilon     = torch.zeros((numSamples, K_d, K_d), dtype=torch.float)
    Vepsilon    = torch.zeros((numSamples, K_d, K_u), dtype=torch.float)
    Chi         = torch.zeros((numSamples, K_d, 1), dtype=torch.float)

    # Iterate over each graph and preprocess them
    for i in range(numSamples):
        A           = torch.from_numpy(list_A[i])
        B           = torch.from_numpy(list_B[i])
        H           = torch.from_numpy(list_H[i])
        G           = torch.from_numpy(list_G[i])
        P           = torch.from_numpy(list_P[i])
        Q           = torch.from_numpy(list_Q[i])

        Delta[i]    = torch.from_numpy(list_Delta[i]).reshape(-1, 1)
        Upsilon[i]  = torch.from_numpy(list_Ups[i]).reshape(-1, 1)
        if K_u == 1:
            Kappa[i]    = torch.from_numpy(list_Kappa[i]).unsqueeze(1)
        else:
            Kappa[i]    = torch.from_numpy(list_Kappa[i])
        if K_d == 1:
            Vkappa[i]   = torch.from_numpy(list_Vkappa[i]).unsqueeze(1)
        else:
            Vkappa[i]   = torch.from_numpy(list_Vkappa[i])
        Xi[i]       = torch.from_numpy(list_Xi[i]).reshape(-1, 1)

        Lambda[i]   = torch.from_numpy(list_Lambda[i]).reshape(-1, 1)
        Nu[i]       = torch.from_numpy(list_Nu[i]).reshape(-1, 1)
        if K_d == 1:
            Epsilon[i]  = torch.from_numpy(list_Eps[i]).unsqueeze(1)
        else:
            Epsilon[i]  = torch.from_numpy(list_Eps[i])
        if K_u == 1:
            Vepsilon[i] = torch.from_numpy(list_Veps[i]).unsqueeze(1)
        else:
            Vepsilon[i] = torch.from_numpy(list_Veps[i])
        Chi[i]      = torch.from_numpy(list_Chi[i]).reshape(-1, 1)

        xu          = torch.reshape(H, (-1, 1))
        xd          = torch.reshape(G, (-1, 1))

        yu          = torch.reshape(P, (-1, 1))
        yd          = torch.reshape(Q, (-1, 1))

        zu          = A
        zd          = B

        # Normalized inputs (LSF coeffs.)
        if apply_log:
            eps     = 1e-12
            xu      = torch.log(torch.clamp(xu, min=eps))
            xd      = torch.log(torch.clamp(xd, min=eps))

        # Inputs: M*K_u x 1 and M*K_d x 1
        X_u[i]      = xu
        X_d[i]      = xd
        # Outputs: K_u x 1 and K_d x 1
        Y_u[i]      = yu
        Y_d[i]      = yd
        # Associations: M*K_u x 1 and M*K_d x 1
        Z_u[i]      = zu
        Z_d[i]      = zd

    return X_u, X_d, Y_u, Y_d, Z_u, Z_d, \
        Delta, Upsilon, Kappa, Vkappa, Xi, \
            Lambda, Nu, Epsilon, Vepsilon, Chi, \
                numSamples, v, mu, P_0, psi, N, P_u, P_d, M, K_u, K_d


# %% Graph dataset
def create_graph_dataset(files_info, normalization_dict=None, apply_log=True):

    graphs_data         = {}
    dataset             = []
    X_tot_u             = []
    X_tot_d             = []
    Y_tot_u             = []
    Y_tot_d             = []
    Z_tot_u             = []
    Z_tot_d             = []
    files_split_dict    = {}

    if normalization_dict is None:
        # Get the statistics over the dataset
        for file_data_path in files_info.keys():
            X_u, X_d, Y_u, Y_d, Z_u, Z_d, _, _, _, _, _, _, _, _, _, _, _, \
                _, _, _, _, _, _, _, _, _, _ = \
                parse_raw_data_file(file_data_path, apply_log)
            X_tot_u.append(X_u.reshape((-1, 1)))
            X_tot_d.append(X_d.reshape((-1, 1)))
            Y_tot_u.append(Y_u.reshape((-1, 1)))
            Y_tot_d.append(Y_d.reshape((-1, 1)))
            Z_tot_u.append(Z_u.reshape((-1, 1)))
            Z_tot_d.append(Z_d.reshape((-1, 1)))
        # Users
        X_tot_u             = torch.cat(X_tot_u)
        Y_tot_u             = torch.cat(Y_tot_u)
        x_mean_u, x_std_u   = torch.mean(X_tot_u, dim=0), torch.std(X_tot_u, dim=0)
        y_mean_u, y_std_u   = torch.mean(Y_tot_u, dim=0), torch.std(Y_tot_u, dim=0)

        # Devices
        X_tot_d             = torch.cat(X_tot_d)
        Y_tot_d             = torch.cat(Y_tot_d)
        x_mean_d, x_std_d   = torch.mean(X_tot_d, dim=0), torch.std(X_tot_d, dim=0)
        y_mean_d, y_std_d   = torch.mean(Y_tot_d, dim=0), torch.std(Y_tot_d, dim=0)

        # Normalize only the input
        y_mean_u            = torch.zeros(1)
        y_std_u             = torch.ones(1)
        y_mean_d            = torch.zeros(1)
        y_std_d             = torch.ones(1)

        x_mean              = torch.cat((x_mean_u, x_mean_d), 0)
        x_std               = torch.cat((x_std_u, x_std_d), 0)
        y_mean              = torch.cat((y_mean_u, y_mean_d), 0)
        y_std               = torch.cat((y_std_u, y_std_d), 0)
        normalization_dict  = {'x_mean': x_mean.tolist(),
                              'x_std': x_std.tolist(),
                              'y_mean': y_mean.tolist(),
                              'y_std': y_std.tolist()}
    else:
        # If the normalization statistics are provided
        x_mean          = torch.tensor(normalization_dict['x_mean'])
        x_std           = torch.tensor(normalization_dict['x_std'])
        y_mean          = torch.tensor(normalization_dict['y_mean'])
        y_std           = torch.tensor(normalization_dict['y_std'])

    # Iterate over each sample of each scenario and save each sample as a graph
    # pytorch geometric structure
    for file_data_path in files_info.keys():
        file_name, file_split_info = files_info[file_data_path]
        files_split_dict[file_name] = file_split_info
        dataset         = []
        X_u, X_d, Y_u, Y_d, Z_u, Z_d, \
            Delta, Upsilon, Kappa, Vkappa, Xi, \
                Lambda, Nu, Epsilon, Vepsilon, Chi, \
                    numSamples, v, mu, P_0, psi, N, P_u, P_d, M, K_u, K_d = \
            parse_raw_data_file(file_data_path, apply_log)
        print(('Preprocessing file {} with {} samples'
               ' (train={}, val={}, test={})')
              .format(file_name, numSamples,
                      int(numSamples*file_split_info[0]),
                      int(numSamples*file_split_info[1]),
                      int(numSamples*file_split_info[2])))

        # Create the edges of the line graph structure where each node
        # represents a link, i.e., combinations of users/devices to APs.
        # In total, we have 5 types (cf. [Par24, Subsection 4.1]):
        AP_usrs_edges       = []  # nodes id from 0 to M*K_u - 1
        AP_devs_edges       = []  # nodes id from 0 to M*K_d - 1
        AP_usrdev_edges     = []  # nodes id from 0 to M*(K_u + K_d) - 1
        AP_devusr_edges     = []  # nodes id from 0 to M*(K_u + K_d) - 1
        usr_APs_edges       = []  # nodes id from 0 to K_u*M - 1
        dev_APs_edges       = []  # nodes id from 0 to K_d*M - 1
        usr_output_edges    = []  # nodes id from 0 to K_d*M - 1
        dev_output_edges    = []  # nodes id from 0 to K_d*M - 1

        # 1st edge type: Same AP shared by two users. In total, we have
        # M*K_u*(K_u - 1) directed edges
        for m in range(M):
            for k1 in range(K_u):
                for k2 in range(k1 + 1, K_u):  # Adding 1 prevents self-loops
                    # source node k1*M + m -> destination node k2*M + m
                    src     = k1*M + m
                    dst     = k2*M + m
                    AP_usrs_edges.append([src, dst])
                    # reverse to make graph unoriented
                    AP_usrs_edges.append([dst, src])
        if len(AP_usrs_edges) == 0:
            AP_usrs_edges = torch.empty((2, 0), dtype=torch.long)
        else:
            AP_usrs_edges = torch.tensor(AP_usrs_edges,
                                         dtype=torch.long).t().contiguous()

        # 2nd edge type: Same AP shared by two devices. In total, we have
        # M*K_d*(K_d - 1) directed edges
        for m in range(M):
            for k1 in range(K_d):
                for k2 in range(k1 + 1, K_d):
                    # source node k1*M + m -> destination node k2*M + m
                    src     = k1*M + m
                    dst     = k2*M + m
                    AP_devs_edges.append([src, dst])
                    # reverse to make graph unoriented
                    AP_devs_edges.append([dst, src])
        if len(AP_devs_edges) == 0:
            AP_devs_edges = torch.empty((2, 0), dtype=torch.long)
        else:
            AP_devs_edges = torch.tensor(AP_devs_edges,
                                         dtype=torch.long).t().contiguous()

        # 3rd edge type: Same AP shared by a user and a device (two terminals).
        # In total, we have 2*M*K_u*(K_d - 1) directed edges. UPDATE: we need
        # to distinguish between i) usr to dev and ii) dev to usr (hence, we
        # have two SEPARATED directed graphs, not joint as in the rest)
        for m in range(M):
            for ku in range(K_u):
                for kd in range(K_d):
                    # source node ku*M + m -> destination node kd*M + m
                    src     = ku*M + m
                    dst     = kd*M + m
                    AP_usrdev_edges.append([src, dst])
                    AP_devusr_edges.append([dst, src])
        if len(AP_usrdev_edges) == 0:
            AP_usrdev_edges = torch.empty((2, 0), dtype=torch.long)
        else:
            AP_usrdev_edges = torch.tensor(AP_usrdev_edges,
                                           dtype=torch.long).t().contiguous()
        if len(AP_devusr_edges) == 0:
            AP_devusr_edges = torch.empty((2, 0), dtype=torch.long)
        else:
            AP_devusr_edges = torch.tensor(AP_devusr_edges,
                                           dtype=torch.long).t().contiguous()

        # 4th edge type: Same user shared by two APs. In total, we have
        # K_u*M*(M - 1) directed edges
        for k in range(K_u):
            for m1 in range(M):
                for m2 in range(m1 + 1, M):
                    # source node k*M + m1 -> destination node k*M + m2
                    src = k*M + m1
                    dst = k*M + m2
                    usr_APs_edges.append([src, dst])
                    # reverse to make graph unoriented
                    usr_APs_edges.append([dst, src])
        if len(usr_APs_edges) == 0:
            usr_APs_edges = torch.empty((2, 0), dtype=torch.long)
        else:
            usr_APs_edges = torch.tensor(usr_APs_edges,
                                         dtype=torch.long).t().contiguous()

        # 5th edge type: Same device shared by two APs. In total, we have
        # K_d*M*(M - 1) directed edges
        for k in range(K_d):
            for m1 in range(M):
                for m2 in range(m1 + 1, M):
                    # source node k*M + m1 -> destination node k*M + m2
                    src = k*M + m1
                    dst = k*M + m2
                    dev_APs_edges.append([src, dst])
                    # reverse to make graph unoriented
                    dev_APs_edges.append([dst, src])
        if len(dev_APs_edges) == 0:
            dev_APs_edges = torch.empty((2, 0), dtype=torch.long)
        else:
            dev_APs_edges = torch.tensor(dev_APs_edges,
                                         dtype=torch.long).t().contiguous()

        # 1st virtual edge type: user-AP links to user
        for k in range(K_u):
            for m in range(M):
                # source node k*M + m -> destination node k
                src = k*M + m
                dst = k
                usr_output_edges.append([src, dst])
        if len(usr_output_edges) == 0:
            usr_output_edges = torch.empty((2, 0), dtype=torch.long)
        else:
            usr_output_edges = torch.tensor(usr_output_edges,
                                            dtype=torch.long).t().contiguous()

        # 2nd virtual edge type: device-AP links to device
        for k in range(K_d):
            for m in range(M):
                # source node k*M + m -> destination node k
                src = k*M + m
                dst = k
                dev_output_edges.append([src, dst])
        if len(dev_output_edges) == 0:
            dev_output_edges = torch.empty((2, 0), dtype=torch.long)
        else:
            dev_output_edges = torch.tensor(dev_output_edges,
                                            dtype=torch.long).t().contiguous()

        # Create and save the pytorch geometric graphs
        for i in tqdm(range(numSamples), desc=file_name):

            xu                  = X_u[i]
            xd                  = X_d[i]
            yu                  = Y_u[i]
            yd                  = Y_d[i]

            eps                 = 0  # 1e-6
            xu                  = (xu - x_mean[0])/(x_std[0] + eps)
            xd                  = (xd - x_mean[1])/(x_std[1] + eps)
            yu                  = (yu - y_mean[0])/(y_std[0] + eps)
            yd                  = (yd - y_mean[1])/(y_std[1] + eps)

            # Create the edges attributes to indicate whether the nodes (links)
            # are active or not, i.e., use the association coefficients
            AP_usrs_att         = []
            AP_devs_att         = []
            AP_usrdev_att       = []
            AP_devusr_att       = []
            usr_APs_att         = []
            dev_APs_att         = []

            A                   = Z_u[i]
            B                   = Z_d[i]

            # 1st edge type
            for m in range(M):
                for k1 in range(K_u):
                    for k2 in range(k1 + 1, K_u):
                        a_1     = A[k1,m]
                        a_2     = A[k2,m]
                        # Attributes
                        if a_1 == a_2:
                            # Both inactive
                            if a_1 == 0:
                                w_12    = [1, 0, 0, 0]
                                w_21    = [1, 0, 0, 0]
                            # Both active
                            else:
                                w_12    = [0, 0, 0, 1]
                                w_21    = [0, 0, 0, 1]
                        else:
                            # #1 inactive and #2 active
                            if a_1 == 0:
                                w_12    = [0, 1, 0, 0]
                                w_21    = [0, 0, 1, 0]
                            # #1 active and #2 inactive
                            else:
                                w_12    = [0, 0, 1, 0]
                                w_21    = [0, 1, 0, 0]
                        AP_usrs_att.append(w_12)
                        AP_usrs_att.append(w_21)
            if len(AP_usrs_att) == 0:
                AP_usrs_att = torch.empty((0, 4), dtype=torch.float)
            else:
                AP_usrs_att = torch.tensor(AP_usrs_att, dtype=torch.float)

            # 2nd edge type
            for m in range(M):
                for k1 in range(K_d):
                    for k2 in range(k1 + 1, K_d):
                        a_1     = B[k1,m]
                        a_2     = B[k2,m]
                        # Attributes
                        if a_1 == a_2:
                            # Both inactive
                            if a_1 == 0:
                                w_12    = [1, 0, 0, 0]
                                w_21    = [1, 0, 0, 0]
                            # Both active
                            else:
                                w_12    = [0, 0, 0, 1]
                                w_21    = [0, 0, 0, 1]
                        else:
                            # #1 inactive and #2 active
                            if a_1 == 0:
                                w_12    = [0, 1, 0, 0]
                                w_21    = [0, 0, 1, 0]
                            # #1 active and #2 inactive
                            else:
                                w_12    = [0, 0, 1, 0]
                                w_21    = [0, 1, 0, 0]
                        AP_devs_att.append(w_12)
                        AP_devs_att.append(w_21)
            if len(AP_devs_att) == 0:
                AP_devs_att = torch.empty((0, 4), dtype=torch.float)
            else:
                AP_devs_att = torch.tensor(AP_devs_att, dtype=torch.float)

            # 3rd edge type (i and ii)
            for m in range(M):
                for ku in range(K_u):
                    for kd in range(K_d):
                        a_1     = A[ku,m]
                        a_2     = B[kd,m]
                        # Attributes
                        if a_1 == a_2:
                            # Both inactive
                            if a_1 == 0:
                                w_12    = [1, 0, 0, 0]
                                w_21    = [1, 0, 0, 0]
                            # Both active
                            else:
                                w_12    = [0, 0, 0, 1]
                                w_21    = [0, 0, 0, 1]
                        else:
                            # #1 inactive and #2 active
                            if a_1 == 0:
                                w_12    = [0, 1, 0, 0]
                                w_21    = [0, 0, 1, 0]
                            # #1 active and #2 inactive
                            else:
                                w_12    = [0, 0, 1, 0]
                                w_21    = [0, 1, 0, 0]
                        AP_usrdev_att.append(w_12)
                        AP_devusr_att.append(w_21)
            if len(AP_usrdev_att) == 0:
                AP_usrdev_att = torch.empty((0, 4), dtype=torch.float)
            else:
                AP_usrdev_att = torch.tensor(AP_usrdev_att, dtype=torch.float)
            if len(AP_devusr_att) == 0:
                AP_devusr_att = torch.empty((0, 4), dtype=torch.float)
            else:
                AP_devusr_att = torch.tensor(AP_devusr_att, dtype=torch.float)

            # 4th edge type
            for k in range(K_u):
                for m1 in range(M):
                    for m2 in range(m1 + 1, M):
                        a_1     = A[k,m1]
                        a_2     = A[k,m2]
                        # Attributes
                        if a_1 == a_2:
                            # Both inactive
                            if a_1 == 0:
                                w_12    = [1, 0, 0, 0]
                                w_21    = [1, 0, 0, 0]
                            # Both active
                            else:
                                w_12    = [0, 0, 0, 1]
                                w_21    = [0, 0, 0, 1]
                        else:
                            # #1 inactive and #2 active
                            if a_1 == 0:
                                w_12    = [0, 1, 0, 0]
                                w_21    = [0, 0, 1, 0]
                            # #1 active and #2 inactive
                            else:
                                w_12    = [0, 0, 1, 0]
                                w_21    = [0, 1, 0, 0]
                        usr_APs_att.append(w_12)
                        usr_APs_att.append(w_21)
            if len(usr_APs_att) == 0:
                usr_APs_att = torch.empty((0, 4), dtype=torch.float)
            else:
                usr_APs_att = torch.tensor(usr_APs_att, dtype=torch.float)

            # 5th edge type
            for k in range(K_d):
                for m1 in range(M):
                    for m2 in range(m1 + 1, M):
                        a_1     = B[k,m1]
                        a_2     = B[k,m2]
                        # Attributes
                        if a_1 == a_2:
                            # Both inactive
                            if a_1 == 0:
                                w_12    = [1, 0, 0, 0]
                                w_21    = [1, 0, 0, 0]
                            # Both active
                            else:
                                w_12    = [0, 0, 0, 1]
                                w_21    = [0, 0, 0, 1]
                        else:
                            # #1 inactive and #2 active
                            if a_1 == 0:
                                w_12    = [0, 1, 0, 0]
                                w_21    = [0, 0, 1, 0]
                            # #1 active and #2 inactive
                            else:
                                w_12    = [0, 0, 1, 0]
                                w_21    = [0, 1, 0, 0]
                        dev_APs_att.append(w_12)
                        dev_APs_att.append(w_21)
            if len(dev_APs_att) == 0:
                dev_APs_att = torch.empty((0, 4), dtype=torch.float)
            else:
                dev_APs_att = torch.tensor(dev_APs_att, dtype=torch.float)

            # Check edge and attribute sizes
            assert AP_usrs_edges.size(1) == AP_usrs_att.size(0)
            assert AP_devs_edges.size(1) == AP_devs_att.size(0)
            assert AP_usrdev_edges.size(1) == AP_usrdev_att.size(0)
            assert AP_devusr_edges.size(1) == AP_devusr_att.size(0)
            assert usr_APs_edges.size(1) == usr_APs_att.size(0)
            assert dev_APs_edges.size(1) == dev_APs_att.size(0)

            # HETEROGENEOUS GRAPH
            data                    = HeteroData()

            # Add types of nodes
            data['usrAP_link'].x    = xu
            data['devAP_link'].x    = xd
            data['usrAP_link'].y    = yu
            data['devAP_link'].y    = yd

            # ... and virtual nodes
            data['usr_power'].num_nodes = K_u
            data['dev_power'].num_nodes = K_d
            data['usr_power'].y         = yu
            data['dev_power'].y         = yd

            # Add types of edges
            data['usrAP_link', 'sameAP', 'usrAP_link'].edge_index   = AP_usrs_edges
            data['devAP_link', 'sameAP', 'devAP_link'].edge_index   = AP_devs_edges
            data['usrAP_link', 'sameAP', 'devAP_link'].edge_index   = AP_usrdev_edges
            data['devAP_link', 'sameAP', 'usrAP_link'].edge_index   = AP_devusr_edges
            data['usrAP_link', 'sameUsr', 'usrAP_link'].edge_index  = usr_APs_edges
            data['devAP_link', 'sameDev', 'devAP_link'].edge_index  = dev_APs_edges

            # ... and virtual edges
            data['usrAP_link', 'aggAP', 'usr_power'].edge_index     = usr_output_edges
            data['devAP_link', 'aggAP', 'dev_power'].edge_index     = dev_output_edges

            # Add edge attributes
            data['usrAP_link', 'sameAP', 'usrAP_link'].edge_attr    = AP_usrs_att
            data['devAP_link', 'sameAP', 'devAP_link'].edge_attr    = AP_devs_att
            data['usrAP_link', 'sameAP', 'devAP_link'].edge_attr    = AP_usrdev_att
            data['devAP_link', 'sameAP', 'usrAP_link'].edge_attr    = AP_devusr_att
            data['usrAP_link', 'sameUsr', 'usrAP_link'].edge_attr   = usr_APs_att
            data['devAP_link', 'sameDev', 'devAP_link'].edge_attr   = dev_APs_att

            # Add metadata: moments, numerology
            data['usrAP_link'].input_mean   = torch.reshape(x_mean[0], (1, 1))
            data['devAP_link'].input_mean   = torch.reshape(x_mean[1], (1, 1))
            data['usrAP_link'].input_std    = torch.reshape(x_std[0], (1, 1))
            data['devAP_link'].input_std    = torch.reshape(x_std[1], (1, 1))
            data['usrAP_link'].output_mean  = torch.reshape(y_mean[0], (1, 1))
            data['devAP_link'].output_mean  = torch.reshape(y_mean[1], (1, 1))
            data['usrAP_link'].output_std   = torch.reshape(y_std[0], (1, 1))
            data['devAP_link'].output_std   = torch.reshape(y_std[1], (1, 1))

            data['devAP_link'].num_users    = K_u
            data['devAP_link'].num_devices  = K_d
            data['devAP_link'].num_APs      = M
            data['usrAP_link'].num_nodes    = M*K_u
            data['devAP_link'].num_nodes    = M*K_d

            # ... and auxiliary variables (SINR and EE)
            data['devAP_link'].delta        = Delta[i].numpy()
            data['devAP_link'].upsilon      = Upsilon[i].numpy()
            data['devAP_link'].kappa        = Kappa[i].numpy()
            data['devAP_link'].varkappa     = Vkappa[i].numpy()
            data['devAP_link'].xi           = Xi[i].numpy()
            data['devAP_link'].lambda_      = Lambda[i].numpy()
            data['devAP_link'].nu           = Nu[i].numpy()
            data['devAP_link'].epsilon      = Epsilon[i].numpy()
            data['devAP_link'].varepsilon   = Vepsilon[i].numpy()
            data['devAP_link'].chi          = Chi[i].numpy()
            data['devAP_link'].v            = torch.tensor(v, dtype=torch.float)
            data['devAP_link'].mu           = torch.tensor(mu, dtype=torch.float)
            data['devAP_link'].P_0          = torch.tensor(P_0, dtype=torch.float)
            data['devAP_link'].psi          = torch.tensor(psi, dtype=torch.float)
            data['devAP_link'].N            = torch.tensor(N, dtype=torch.float)
            data['devAP_link'].P_u_max      = torch.tensor(P_u, dtype=torch.float)
            data['devAP_link'].P_d_max      = torch.tensor(P_d, dtype=torch.float)

            dataset.append(data)

        graphs_data[file_name] = dataset

    return graphs_data, files_split_dict, normalization_dict


# %% Main
if __name__ == "__main__":

    data_path       = sys.argv[1]
    save_filename   = 'dataset_train.pt'

    normalization_config    = 'normalization_config.yaml'
    normalization_dict      = None
    if os.path.exists(normalization_config):
        with open(normalization_config, 'r') as config_file:
            normalization_dict = yaml.safe_load(config_file)
        print('{} file found!'.format(normalization_config))

    test_files      = []
    test_splits     = [(0, 0, 1.0)] * len(test_files)
    val_files       = []
    val_splits      = [(0, 0.5, 0.5)] * len(val_files)
    train_files     = ['Kd10_Ku2_L4_M10_Ms5_N255_R1_10.npz',
                       'Kd10_Ku2_L4_M5_Ms5_N255_R1_10.npz',
                       'Kd5_Ku1_L4_M10_Ms5_N255_R1_10.npz',
                       'Kd10_Ku1_L4_M10_Ms5_N255_R1_10.npz',
                       'Kd10_Ku2_L4_M10_Ms1_N255_R1_10.npz']
    train_splits    = [(0.8, 0.1, 0.1)] * len(train_files)
    files           = test_files + val_files + train_files
    splits          = test_splits + val_splits + train_splits

    files_info = {}
    for filename, split in zip(files, splits):
        basename = os.path.splitext(filename)[0]
        files_info[os.path.join(data_path, filename)] = (basename, split)

    dataset, files_split_dict, normalization_dict = \
        create_graph_dataset(files_info, normalization_dict)

    # Create normalization_config file
    if not os.path.exists(normalization_config):
        with open(normalization_config, 'w') as config_file:
            yaml.dump(normalization_dict, config_file,
                      default_flow_style=False)
        print('new {} file created!'.format(normalization_config))

    # Create dataset file
    torch.save((dataset, files_split_dict), save_filename)
