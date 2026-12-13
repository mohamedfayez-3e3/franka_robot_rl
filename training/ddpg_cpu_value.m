function value = ddpg_cpu_value(value)
%DDPG_CPU_VALUE Read a single DDPG output as a CPU numeric array.
if iscell(value), value = value{1}; end
if isa(value,'dlarray'), value = extractdata(value); end
if isa(value,'gpuArray'), value = gather(value); end
value = double(value);
end
