function spec = joint_increment_action_spec(maxJointIncrement)
%JOINT_INCREMENT_ACTION_SPEC Seven symmetric bounds for per-step arm increments.
limits = maxJointIncrement*ones(7,1);
spec = rlNumericSpec([7 1],'LowerLimit',-limits,'UpperLimit',limits);
spec.Name = 'Seven arm joint increments';
end
