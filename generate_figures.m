%{
© 2026 Nokia
Licensed under the BSD 3-Clause License
SPDX-License-Identifier: BSD-3-Clause
%}

%% -------------------------- Generate Figures ------------------------- %%
delete(gcp('nocreate')); clear; close all; diary off; clc;

% Load results
datapath    = 'results';
addpath(datapath);
d           = dir(fullfile(datapath,'*.mat'));
numPowers   = [5 0];

% Plot configuration
colors      = {[0 0.4470 0.7410], [0.8500 0.3250 0.0980], [0.9290 0.6940 0.1250], ...
                [0.4940 0.1840 0.5560], [0.4660 0.6740 0.1880], [0.3010 0.7450 0.9330], ...
                [0.6350 0.0780 0.1840], [0 0 0]};
line        = {'-','-','-','-','-','-','-','-'};
legendName  = {'GNN: $\alpha = 0, \beta = 0$','GNN: $\alpha = 0, \beta = 1$', 'GNN: $\alpha = 1, \beta = 0$','GNN: $\alpha = 1, \beta = 1$'};    
plotType    = 1;
id          = 2;
ind_d       = 1:length(d);
nameFig     = 'training loss';
marker      = {'none','none','none','none','none','none','none','none'};
d           = d(ind_d);
ind_PC      = 1;                                                    
ind         = [];
colors([id 1])      = colors([1 id]);
numPoints           = 100;

% EE (mMTC+)
figure; hold on;
for j = 1:length(d)
    load(d(j).name);    
    for i = 1:sum(numPowers)        
        k = j;
        if i ~= ind_PC                                                  
            continue;
        end        
                        
        % True
        if k == 1
            aux_EE          = EE;
            [y,x]           = ecdf(aux_EE(:));
            plot(x,y,'Color',[0 0 0],'LineStyle','--','Marker','none','LineWidth',2);
        end
            
        % Estimation
        aux_EE          = EE_hat;
        [y,x]           = ecdf(aux_EE(:));
        marker_indices  = round(linspace(1,length(x),20));
        plot(x,y,'Color',colors{k},'LineStyle',line{k},'Marker',marker{k},...
            'MarkerFaceColor','w','MarkerIndices',marker_indices,'LineWidth',2);                  
    end    
end
hold off;
xlabel('Energy efficiency per mMTC+ device [Mb/J]','Interpreter','Latex'); ylabel('CDF','Interpreter','Latex');
title(['Energy efficiency vs ' nameFig ' (mMTC+)'],'Interpreter','Latex');
legend([{'Sequential FP'}, legendName],'Interpreter','Latex','Location','Southeast');
set(gca,'fontsize', 20); box on; grid on;
set(gca,'XMinorTick','on','YMinorTick','on');
set(gca,'TickLabelInterpreter','Latex');
ylim([0 1]);

% Rate (eMBB+)
figure; hold on;
for j = 1:length(d)
    load(d(j).name);    
    for i = 1:sum(numPowers)        
        k = j;
        if i ~= ind_PC                                                  
            continue;
        end                        

        % True
        if k == 1
            aux_R           = Ru;
            [y,x]           = ecdf(aux_R(:));
            plot(x,y,'Color',[0 0 0],'LineStyle','--','Marker','none','LineWidth',2);                
        end
            
        % Estimation
        aux_R           = Ru_hat;
        [y,x]           = ecdf(aux_R(:));
        marker_indices  = round(linspace(1,length(x),20));
        plot(x,y,'Color',colors{k},'LineStyle',line{k},'Marker',marker{k},...
            'MarkerFaceColor','w','MarkerIndices',marker_indices,'LineWidth',2);                    
    end    
end
if plotType ~= 1
    n       = round(length(x)/2);
    x       = ones(2*n,1);                                                 
    y       = [zeros(n,1); ones(n,1)];
    plot(x,y,'Color',[0 0 0],'LineStyle','--','LineWidth',2);    
end
hold off;
xlabel('Minimum data rate per eMBB+ user [Mbps]','Interpreter','Latex'); ylabel('CDF','Interpreter','Latex');
title(['Minimum data rate vs ' nameFig ' (eMBB+)'],'Interpreter','Latex');
legend([{'Sequential FP'}, legendName],'Interpreter','Latex','Location','Southeast');
set(gca,'fontsize', 20); box on; grid on;
set(gca,'XMinorTick','on','YMinorTick','on');
set(gca,'TickLabelInterpreter','Latex');
ylim([0 1]);

rmpath(datapath);