function values = ddpg_parameters(approximator)
%DDPG_PARAMETERS Read learnable values into ordinary CPU arrays for comparison.
values = getLearnableParameters(approximator);
for k = 1:numel(values)
    value = values{k};
    if isa(value,'dlarray'), value = extractdata(value); end
    if isa(value,'gpuArray'), value = gather(value); end
    assert(all(isfinite(value),'all'),'Approximator contains nonfinite parameters.');
    values{k} = value;
end
end
