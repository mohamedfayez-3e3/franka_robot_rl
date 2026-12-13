function hardware = verify_ddpg_device(agent,observation,hardware)
%VERIFY_DDPG_DEVICE Verify both approximators and exercise their actual models.
actor = getActor(agent);
critic = getCritic(agent);
hardware.ActorUseDevice = char(actor.UseDevice);
hardware.CriticUseDevice = char(critic.UseDevice);
assert(strcmpi(actor.UseDevice,hardware.Resolved) && strcmpi(critic.UseDevice,hardware.Resolved), ...
    'Actor and critic must both use the resolved device.');
action = ddpg_cpu_value(getAction(actor,{observation}));
q = ddpg_cpu_value(getValue(critic,{observation},{action}));
assert(all(isfinite(action),'all') && isscalar(q) && isfinite(q), ...
    'Actor or critic inference through the RL API was invalid.');

% R2023a can return CPU outputs through the RL API. Probe the underlying
% dlnetworks with stored weights and explicit dlarray inputs on the device.
actorModel = getModel(actor);
criticModel = getModel(critic);
x = single(observation);
gpu = strcmp(hardware.Resolved,'gpu');
if gpu, x = gpuArray(x); end
x = dlarray(x,'CB');
modelAction = predict(actorModel,x);
[found,inputOrder] = ismember(criticModel.InputNames,{'observation','action'});
assert(numel(inputOrder) == 2 && all(found),'Unexpected DDPG critic inputs.');
inputs = {x,modelAction};
modelQ = predict(criticModel,inputs{inputOrder});
hardware.ActorModelOutputOnGPU = isa(extractdata(modelAction),'gpuArray');
hardware.CriticModelOutputOnGPU = isa(extractdata(modelQ),'gpuArray');
assert(hardware.ActorModelOutputOnGPU == gpu && hardware.CriticModelOutputOnGPU == gpu && ...
    all(isfinite(ddpg_cpu_value(modelAction)),'all') && isfinite(ddpg_cpu_value(modelQ)), ...
    'The actor or critic model failed the device inference probe.');
if gpu
    device = gpuDevice;
    wait(device);
    hardware.AvailableMemoryAfterProbeBytes = device.AvailableMemory;
end
end
