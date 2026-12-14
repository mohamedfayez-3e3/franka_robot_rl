function fingerprint = ddpg_parameter_fingerprint(approximator)
%DDPG_PARAMETER_FINGERPRINT SHA-256 of ordered types, shapes and parameter bytes.
parameters = ddpg_parameters(approximator);
digest = java.security.MessageDigest.getInstance('SHA-256');
for k = 1:numel(parameters)
    value = parameters{k};
    header = sprintf('%d|%s|%s|',k,class(value),mat2str(size(value)));
    digest.update(typecast(uint8(header),'int8'));
    digest.update(typecast(value(:),'int8'));
end
bytes = typecast(digest.digest(),'uint8');
fingerprint = lower(reshape(dec2hex(bytes,2)',1,[]));
end
