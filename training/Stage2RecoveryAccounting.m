classdef Stage2RecoveryAccounting < handle
    %STAGE2RECOVERYACCOUNTING Persist the latest transition count during unwind.
    properties
        Status = 'incomplete'
        Phase = 'initialization'
    end

    properties (Access = private)
        ActualSteps = 0
        Folder
        Metadata
    end

    methods
        function state = Stage2RecoveryAccounting(folder,checkpoint,settings,budget)
            state.Folder = folder;
            state.Metadata = struct('Checkpoint',checkpoint,'Settings',settings, ...
                'RequestedSteps',budget,'OfficialStage2StepsAdded',0);
        end

        function cleanup = flushOnExit(state)
            % Capture only the handle. The runner's nested observer can be
            % destroyed before this callback executes.
            cleanup = onCleanup(@() write(state));
        end

        function recordStep(state,totalSteps)
            state.ActualSteps = totalSteps;
            if mod(totalSteps,250) == 0, state.write(); end
        end

        function write(state)
            try
                progress = state.Metadata;
                progress.ActualSteps = state.ActualSteps;
                progress.Status = state.Status;
                progress.Phase = state.Phase;
                pending = fullfile(state.Folder,'recovery_accounting.tmp');
                file = fullfile(state.Folder,'recovery_accounting.json');
                writelines(string(jsonencode(progress,'PrettyPrint',true)),pending);
                [written,message] = movefile(pending,file,'f');
                if ~written, error('Progress3:RecoveryAccountingMove','%s',message); end
            catch cause
                % A warning promoted to an error must also leave the
                % original exception intact during stack unwind.
                try
                    warning('Progress3:RecoveryAccountingWrite','%s',cause.message);
                catch
                end
            end
        end
    end
end
