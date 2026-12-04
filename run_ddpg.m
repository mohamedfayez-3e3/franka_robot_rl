function report = run_ddpg(varargin)
%RUN_DDPG One-command launcher for the Progress 2 live DDPG workflow.
% From the project root: run_ddpg
projectRoot=fileparts(mfilename('fullpath'));
addpath(fullfile(projectRoot,'code'),fullfile(projectRoot,'environment'), ...
    fullfile(projectRoot,'functions'),fullfile(projectRoot,'tests'), ...
    fullfile(projectRoot,'training'),fullfile(projectRoot,'visualization'));
if isempty(varargin)
    cfg=ddpg_config();
elseif numel(varargin)==1 && isstruct(varargin{1})
    cfg=ddpg_config(varargin{1});
else
    if mod(numel(varargin),2)~=0
        error('Progress2:RunDDPGNameValue','Supply name/value pairs or one override structure.');
    end
    overrides=struct();
    for k=1:2:numel(varargin)
        overrides.(char(varargin{k}))=varargin{k+1};
    end
    cfg=ddpg_config(overrides);
end
report=train_ddpg(cfg);
end
