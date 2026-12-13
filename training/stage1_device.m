function hardware = stage1_device(device,gpuIndex,allowCPUFallback)
%STAGE1_DEVICE Resolve the requested device before creating approximators.
device = validatestring(device,{'cpu','gpu'});
hardware = struct('Requested',device,'Resolved',device,'GPUName','', ...
    'GPUIndex',NaN,'ComputeCapability','','AvailableMemoryBytes',NaN, ...
    'FallbackReason','','MATLABVersion',version,'Platform',computer);
if strcmp(device,'cpu'), return; end
try
    if isempty(ver('parallel')) || ~license('test','Distrib_Computing_Toolbox')
        error('Progress3:NoParallelToolbox','GPU mode requires Parallel Computing Toolbox.');
    end
    % Selecting the active device by index would reset its RNG and memory.
    gpu = gpuDevice;
    if gpu.Index ~= gpuIndex, gpu = gpuDevice(gpuIndex); end
    probe = gpuArray(single(2));
    assert(gather(probe.^2) == 4,'CUDA device did not complete a computation.');
    hardware.GPUIndex = gpu.Index;
    hardware.GPUName = gpu.Name;
    hardware.ComputeCapability = gpu.ComputeCapability;
    hardware.AvailableMemoryBytes = gpu.AvailableMemory;
catch cause
    if ~allowCPUFallback
        error('Progress3:GPUUnavailable','GPU mode could not start: %s',cause.message);
    end
    warning('Progress3:CPUFallback','Falling back to CPU: %s',cause.message);
    hardware.Resolved = 'cpu';
    hardware.FallbackReason = cause.message;
end
end
