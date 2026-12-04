function observation = construct_observation(q, eePosition, obstacleCenter, targetPosition, obstacleRadius)
%CONSTRUCT_OBSERVATION Construct the documented 17-element state.
q = q(:); eePosition = eePosition(:); obstacleCenter = obstacleCenter(:); targetPosition = targetPosition(:);
if numel(q) ~= 7 || numel(eePosition) ~= 3 || numel(obstacleCenter) ~= 3 || numel(targetPosition) ~= 3
    error('Progress2:ObservationDimensions', 'Observation inputs have invalid dimensions.');
end
observation = [q; eePosition; obstacleCenter; targetPosition; obstacleRadius];
end
