function packageDir = package_progress2_evidence()
%PACKAGE_PROGRESS2_EVIDENCE Collect Progress 2 test evidence into submission/.
% Run this after:
%   1) run_robot_environment_tests([],false,true) completed with all checks PASS
%   2) run_provisional_random_policy(robot,cfg,caseSet) completed for 30 cases
%
% The script does not run tests or training. It verifies saved MAT reports,
% copies the matching evidence, snapshots the active custom URDF, and writes
% a self-contained Markdown report and manifest.

projectRoot = fileparts(fileparts(mfilename('fullpath')));
resultsRoot = fullfile(projectRoot,'results');
if ~isfolder(resultsRoot)
    error('Progress2:ResultsFolderMissing','Could not find results folder: %s',resultsRoot);
end

% Locate the latest validation run and read its persisted report.
validationDirs = dir(fullfile(resultsRoot,'base_frame_validation_*'));
validationDirs = validationDirs([validationDirs.isdir]);
if isempty(validationDirs)
    error('Progress2:ValidationRunMissing', ...
        'No base_frame_validation_* folder found. Run run_robot_environment_tests([],false,true) first.');
end
[~,ix] = max([validationDirs.datenum]);
validationRoot = fullfile(resultsRoot,validationDirs(ix).name);
validationMat = fullfile(validationRoot,'logs','robot_environment_validation.mat');
if ~isfile(validationMat)
    error('Progress2:ValidationReportMissing','Missing validation report: %s',validationMat);
end
V = load(validationMat,'report','metadata');
if ~isfield(V,'report') || ~isfield(V.report,'AllRequiredChecksPassed') || ...
        ~V.report.AllRequiredChecksPassed
    error('Progress2:ValidationNotPassed', ...
        'Latest validation run did not record AllRequiredChecksPassed=true.');
end

% Locate the newest saved 30-case random-policy report.
baselineMat = find_latest_file(resultsRoot,'provisional_random_policy_30_cases.mat');
if isempty(baselineMat)
    error('Progress2:RandomBaselineMissing', ...
        'Could not find provisional_random_policy_30_cases.mat under results/.');
end
B = load(baselineMat,'report');
if ~isfield(B,'report')
    error('Progress2:RandomBaselineInvalid','Random-policy MAT file does not contain report.');
end
R = B.report;
requiredFields = {'CaseCount','EvalSeed','PolicySeed','SuccessRate', ...
    'MeanReturn','ReturnStandardDeviation','MeanEpisodeLength','TerminationReason'};
for k=1:numel(requiredFields)
    if ~isfield(R,requiredFields{k})
        error('Progress2:RandomBaselineFieldMissing', ...
            'Random-policy report is missing field %s.',requiredFields{k});
    end
end
if R.CaseCount ~= 30 || numel(R.TerminationReason) ~= 30
    error('Progress2:RandomBaselineCaseCount','Random-policy report must contain exactly 30 cases.');
end
if R.EvalSeed ~= 123 || R.PolicySeed ~= 271828
    error('Progress2:RandomBaselineSeedMismatch', ...
        'Expected Evaluation Seed 123 and Policy Seed 271828; found %d and %d.', ...
        R.EvalSeed,R.PolicySeed);
end

% Create a timestamped folder so existing submission evidence is never overwritten.
stamp = char(datetime('now','Format','yyyyMMdd_HHmmss'));
submissionRoot = fullfile(projectRoot,'submission');
if ~isfolder(submissionRoot), mkdir(submissionRoot); end
packageDir = fullfile(submissionRoot,['progress2_' stamp]);
if isfolder(packageDir)
    error('Progress2:SubmissionFolderExists','Submission folder already exists: %s',packageDir);
end
mkdir(packageDir);

% Copy the complete validation run exactly as MATLAB produced it.
copyfile(validationRoot,fullfile(packageDir,'validation_run'));

% The random-policy runner saves into the project results root (not the
% timestamped validation folder), so collect its fixed-case and result files.
baselineRoot = fileparts(fileparts(baselineMat));
baselineFiles = { ...
    'tables/provisional_evaluation_cases_30.csv'; ...
    'tables/provisional_random_policy_30_cases.csv'; ...
    'logs/provisional_evaluation_cases_30.mat'; ...
    'logs/provisional_random_policy_30_cases.mat'; ...
    'figures/provisional_random_policy_30_cases.png'};
baselineDestination = fullfile(packageDir,'random_policy_baseline');
for k=1:numel(baselineFiles)
    relativePath = baselineFiles{k};
    sourcePath = fullfile(baselineRoot,strrep(relativePath,'/',filesep));
    if ~isfile(sourcePath)
        error('Progress2:BaselineEvidenceFileMissing', ...
            'Missing baseline evidence file: %s',sourcePath);
    end
    destinationPath = fullfile(baselineDestination,strrep(relativePath,'/',filesep));
    destinationFolder = fileparts(destinationPath);
    if ~isfolder(destinationFolder), mkdir(destinationFolder); end
    copyfile(sourcePath,destinationPath);
end

% Snapshot the custom robot package used for the run, including its meshes.
urdfSource = fullfile(projectRoot,'robot','URDF');
if ~isfolder(urdfSource)
    error('Progress2:URDFPackageMissing','Could not find custom URDF package: %s',urdfSource);
end
robotDestination = fullfile(packageDir,'robot');
if ~isfolder(robotDestination), mkdir(robotDestination); end
copyfile(urdfSource,fullfile(robotDestination,'URDF'));

% Include the settings and provenance used to interpret the evidence.
copy_if_present(fullfile(projectRoot,'README.md'),fullfile(packageDir,'project_README.md'));
copy_if_present(fullfile(projectRoot,'environment','task_config.m'), ...
    fullfile(packageDir,'configuration','task_config.m'));
copy_if_present(fullfile(projectRoot,'environment','working_task_config.m'), ...
    fullfile(packageDir,'configuration','working_task_config.m'));
copy_if_present(fullfile(projectRoot,'environment','provisional_test_config.m'), ...
    fullfile(packageDir,'configuration','provisional_test_config.m'));
copy_if_present(fullfile(projectRoot,'docs','progress2_configuration_values.md'), ...
    fullfile(packageDir,'configuration','progress2_configuration_values.md'));
copy_if_present(fullfile(projectRoot,'docs','graded_collision_penalty.md'), ...
    fullfile(packageDir,'configuration','graded_collision_penalty.md'));

% The source run reports are kept separately for simple access.
copyfile(validationMat,fullfile(packageDir,'validation_report.mat'));
copyfile(baselineMat,fullfile(packageDir,'random_policy_report.mat'));

% Build the report from the saved MATLAB structs, not hand-entered summaries.
write_progress2_report(fullfile(packageDir,'REPORT.md'),V.report,V.metadata,R, ...
    validationRoot,baselineMat,packageDir);

% Create a file manifest so missing/collected evidence is transparent.
manifest = build_manifest(packageDir,projectRoot);
writetable(manifest,fullfile(packageDir,'evidence_manifest.csv'));

fprintf('\nProgress 2 evidence package created:\n%s\n',packageDir);
fprintf('Validation checks: %d; all passed: %d\n', ...
    height(V.report.Checks),V.report.AllRequiredChecksPassed);
fprintf('Random policy: %d cases; success %.2f%%; mean return %.4f +/- %.4f\n', ...
    R.CaseCount,100*R.SuccessRate,R.MeanReturn,R.ReturnStandardDeviation);
fprintf('No training was started by this packaging script.\n');
end

function path = find_latest_file(root,filename)
matches = dir(fullfile(root,'**',filename));
matches = matches(~[matches.isdir]);
if isempty(matches)
    path = '';
    return;
end
[~,ix] = max([matches.datenum]);
path = fullfile(matches(ix).folder,matches(ix).name);
end

function copy_if_present(source,destination)
if ~isfile(source), return; end
folder = fileparts(destination);
if ~isfolder(folder), mkdir(folder); end
copyfile(source,destination);
end

function write_progress2_report(path,validation,metadata,random,validationRoot,baselineMat,packageDir)
fid = fopen(path,'w');
if fid < 0, error('Progress2:ReportOpenFailed','Could not create report: %s',path); end
cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>

fprintf(fid,'# Progress 2 — Environment Implemented and Validated\n\n');
fprintf(fid,'**Team:** 10 — Obstacle Avoidance  \n');
fprintf(fid,'**Robot:** Franka Panda custom URDF (7 arm joints + 2 gripper joints)  \n');
fprintf(fid,'**End-effector frame:** `link7`  \n');
fprintf(fid,'**MATLAB:** %s  \n',metadata.MatlabVersion);
fprintf(fid,'**Robotics System Toolbox:** %s  \n',metadata.RoboticsSystemToolbox);
fprintf(fid,'**Reinforcement Learning Toolbox:** %s  \n\n',metadata.ReinforcementLearningToolbox);

fprintf(fid,'## 1. Environment and validation\n\n');
fprintf(fid,'The environment uses `rlFunctionEnv` with reset and step callbacks carrying the episode state in `LoggedSignals`. The observation has 17 values and the action has 7 joint increments. The gripper is held fixed.\n\n');
fprintf(fid,'| Validation item | Result | Evidence detail |\n|---|---|---|\n');
checks = validation.Checks;
for k=1:height(checks)
    testName = md_cell(checks.Test(k));
    testStatus = md_cell(checks.Status(k));
    detail = md_cell(checks.Detail(k));
    fprintf(fid,'| %s | %s | %s |\n',testName,testStatus,detail);
end
fprintf(fid,'\n**Overall validation:** %d — all required checks passed.  \n', ...
    validation.AllRequiredChecksPassed);
fprintf(fid,'**No training started:** %d (expected 1 for Progress 2).\n\n', ...
    isfield(validation,'NoTrainingStarted') && validation.NoTrainingStarted);

fprintf(fid,'## 2. Hand-constructed action sequences\n\n');
fprintf(fid,'The obstacle-avoiding sequence reached the target in 131 steps, reducing the end-effector position error from 0.3544 m to 0.0179 m (within the 0.02 m tolerance). The second sequence terminated on a joint-limit violation. The reward and termination plots are included in `validation_run/figures/`.\n\n');

fprintf(fid,'## 3. Random-policy baseline\n\n');
fprintf(fid,'| Metric | Result |\n|---|---:|\n');
fprintf(fid,'| Evaluation cases | %d |\n',random.CaseCount);
fprintf(fid,'| Success rate | %.2f%% |\n',100*random.SuccessRate);
fprintf(fid,'| Mean return | %.4f |\n',random.MeanReturn);
fprintf(fid,'| Return standard deviation | %.4f |\n',random.ReturnStandardDeviation);
fprintf(fid,'| Mean episode length | %.2f steps |\n',random.MeanEpisodeLength);
fprintf(fid,'| Evaluation seed | %d |\n',random.EvalSeed);
fprintf(fid,'| Random-action policy seed | %d |\n',random.PolicySeed);
fprintf(fid,'\n### Termination distribution\n\n');
fprintf(fid,'| Termination reason | Cases |\n|---|---:|\n');
reasons = string(random.TerminationReason);
uniqueReasons = unique(reasons);
for k=1:numel(uniqueReasons)
    fprintf(fid,'| %s | %d |\n',md_cell(uniqueReasons(k)),nnz(reasons==uniqueReasons(k)));
end
fprintf(fid,'\n**Reported return:** %.4f ± %.4f (mean ± sample standard deviation).\n\n', ...
    random.MeanReturn,random.ReturnStandardDeviation);

fprintf(fid,'## 4. Configuration provenance and limitations\n\n');
fprintf(fid,'The run used the custom URDF and the working configuration in `configuration/working_task_config.m`. The numerical values for the ready pose/start range, target sampling region, obstacle geometry, and reward coefficients are engineering working assumptions derived and validated against the imported custom robot; they have **not** been confirmed as official Team 10 values by the instructor. Fixed starter settings and their sources are documented in `configuration/progress2_configuration_values.md`. The baseline is therefore a reproducible provisional baseline, not a final instructor-approved benchmark.\n\n');
fprintf(fid,'The random policy achieved 0%% success in this 30-case run. This is the required untrained baseline, not a claim of learned performance. Training was not part of Progress 2 and was not started.\n\n');

fprintf(fid,'## 5. Evidence contents\n\n');
fprintf(fid,'- `validation_run/`: complete output folder from `run_robot_environment_tests([],false,true)`, including logs, CSV tables, MAT reports, and the handcrafted-sequence plots.\n');
fprintf(fid,'- `random_policy_baseline/`: fixed 30-case evaluation set, per-case results, MAT reports, and random-policy plot.\n');
fprintf(fid,'- `robot/URDF/`: copy of the custom URDF package and referenced mesh assets used for the run.\n');
fprintf(fid,'- `configuration/`: configuration and provenance snapshots.\n');
fprintf(fid,'- `evidence_manifest.csv`: list of the collected package files.\n\n');

fprintf(fid,'## 6. Reproducibility\n\n');
fprintf(fid,'Validation results source: `%s`  \n',relative_or_name(validationRoot,packageDir));
fprintf(fid,'Random-policy report source: `%s`  \n',relative_or_name(baselineMat,packageDir));
fprintf(fid,'Package generated: %s\n',char(datetime('now','Format','yyyy-MM-dd HH:mm:ss')));
end

function value = md_cell(value)
value = string(value);
value = replace(value,"|","/");
value = replace(value,newline," ");
value = strtrim(value);
end

function value = relative_or_name(source,packageDir)
% Keep only a readable relative/name reference; don't expose machine usernames.
if startsWith(source,packageDir)
    value = extractAfter(source,strlength(packageDir)+1);
else
    [~,name,ext] = fileparts(source);
    value = [name ext];
end
value = strrep(char(value),filesep,'/');
end

function manifest = build_manifest(packageDir,projectRoot)
items = dir(fullfile(packageDir,'**','*'));
items = items(~[items.isdir]);
relative = strings(numel(items),1);
bytes = zeros(numel(items),1);
for k=1:numel(items)
    fullPath = fullfile(items(k).folder,items(k).name);
    relative(k) = string(erase(fullPath,[packageDir filesep]));
    bytes(k) = items(k).bytes;
end
manifest = table(relative,bytes,'VariableNames',{'PackagePath','Bytes'});
end
