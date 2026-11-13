clear; clc; close all;

% ✅ Close all models except the one we need
models = setdiff(find_system('Type','block_diagram'), {'ACC_system_using_MPC_4'});
cellfun(@bdclose, models);

%% === PARAMETERS ===
Ts = 0.1;
PH = 60;
CH_values = [5, 10, 15];
sim_time = 60;

% Vehicle dynamics
m = 1500;
tau = 0.5;
t = tau;
assignin('base', 't', t);

c_d = 0.3; c_f = 15; v0 = 30;
k_drag = (2 * c_d * v0 + c_f) / m;
assignin('base', 'k_drag', k_drag);

% ACC config
v_set = 30; t_gap = 2; d_min = 5;
assignin('base', 'v_set', v_set);
assignin('base', 't_gap', t_gap);
assignin('base', 'd_min', d_min);

% Initial conditions
v0_lead = 30; x0_lead = 50;
v0_ego = 30; x0_ego = 0;
assignin('base', 'x0_lead', x0_lead);
assignin('base', 'x0_ego', x0_ego);

% Output file
excel_file = 'C:\Users\Engr Andrew\Desktop\ACC PROJECT\final code\ACC_MPC_Sweep_Results_WithMetrics.xlsx';

%% === PLANT MODEL ===
G = tf(1, conv([tau 1], [1 k_drag]));
plant_ss = c2d(ss(G), Ts);
[A, B, C, D] = ssdata(plant_ss);

C = [C; C];
D = [D, 0, 0; D, 0, 0];
B = [B, zeros(size(B,1), 2)];

plant_md = ss(A, B, C, D, Ts);
plant_md = setmpcsignals(plant_md, 'MV', 1, 'MD', [2 3], 'MO', [1 2]);

%% === SIMULATION & METRIC EVALUATION LOOP ===
for i = 1:length(CH_values)
    CH = CH_values(i);
    fprintf('\n🔁 Simulating CH = %d\n', CH);

    % Create and configure MPC object
    mpc_obj = mpc(plant_md, Ts, PH, CH);
    mpc_obj.MV(1).Min = -3;
    mpc_obj.MV(1).Max = 2;
    mpc_obj.Weights.MV = 0.1;
    mpc_obj.Weights.MVRate = 0.5;
    mpc_obj.Weights.OV = [1 0];
    
    % Debug output to verify settings
    fprintf('MPC Settings: PH = %d, CH = %d, Weights = [MV: %.2f, MVRate: %.2f, OV: %.2f %.2f]\n', ...
        mpc_obj.PredictionHorizon, mpc_obj.ControlHorizon, ...
        mpc_obj.Weights.MV, mpc_obj.Weights.MVRate, ...
        mpc_obj.Weights.OV(1), mpc_obj.Weights.OV(2));
    
    assignin('base', 'mpc_controller', mpc_obj);
    disp(get(mpc_obj, 'Weights')); % Debug check

    % Force Simulink to use mpc_controller with correct parameter 'mpcobj'
    set_param('ACC_system_using_MPC_4/MPC Controller', 'mpcobj', 'mpc_controller');

    % Simulate
    simOut = sim('ACC_system_using_MPC_4', 'StopTime', num2str(sim_time));
    logsout = simOut.logsout;

    % Extract signals
    time = logsout{1}.Values.Time;
    v_ego = extractSignal(logsout, 'v_ego');
    v_lead = extractSignal(logsout, 'v_lead');
    a_ego = extractSignal(logsout, 'a_ego');
    a_lead = extractSignal(logsout, 'a_lead');
    d_rel = extractSignal(logsout, 'd_rel');
    safe_distance = extractSignal(logsout, 'safe_distance');
    v_set_dynamic = extractSignal(logsout, 'v_set_dynamic');

    % Compute derived values
    jerk_ego = [0; diff(a_ego)] / Ts;
    jerk_lead = [0; diff(a_lead)] / Ts;

    %% === METRICS ===
    rmse = sqrt(mean((v_ego - v_set_dynamic).^2));

    % Settling time = when v_ego remains within 2% of v_set_dynamic
    tol = 0.02 * v_set;
    idx_settled = find(abs(v_ego - v_set_dynamic) < tol, 1, 'last');
    settling_time = time(idx_settled);

    % Response time = first time v_ego gets within 5% of v_set_dynamic
    resp_tol = 0.05 * v_set;
    idx_response = find(abs(v_ego - v_set_dynamic) <= resp_tol, 1);
    response_time = time(idx_response);

    % Min violation
    dist_violation = safe_distance - d_rel;
    min_violation = max(0, max(dist_violation));

    %% === SAVE TO EXCEL ===
    T = table(time, v_ego, v_lead, a_ego, a_lead, jerk_ego, jerk_lead, d_rel, safe_distance, v_set_dynamic, ...
        'VariableNames', {'Time_sec', 'Velocity_Ego', 'Velocity_Lead', 'Accel_Ego', 'Accel_Lead', ...
        'Jerk_Ego', 'Jerk_Lead', 'Distance_Rel', 'Safe_Distance', 'v_set_dynamic'});

    sheet_name = ['CH_' num2str(CH)];
    writetable(T, excel_file, 'Sheet', sheet_name);

    metrics = table(PH, CH, rmse, settling_time, response_time, min_violation, ...
        'VariableNames', {'PH', 'CH', 'RMSE', 'SettlingTime', 'ResponseTime', 'MinDistViolation'});
    writetable(metrics, excel_file, 'Sheet', [sheet_name '_metrics']);

    fprintf('✅ Excel saved: %s (sheets: %s, %s_metrics)\n', excel_file, sheet_name, sheet_name);

    %% === PLOT ===
    figure('Name', sprintf('Performance CH = %d', CH), 'NumberTitle', 'off');
    subplot(3,1,1)
    plot(time, a_ego, 'r', time, a_lead, 'b'); grid on;
    ylabel('m/s^2'); title(sprintf('Acceleration (CH = %d)', CH)); legend('Ego','Lead');

    subplot(3,1,2)
    plot(time, v_ego, 'r', time, v_lead, 'b'); hold on;
    plot(time, v_set_dynamic, '--k'); grid on;
    ylabel('m/s'); title('Velocity'); legend('Ego','Lead','Set');

    subplot(3,1,3)
    plot(time, d_rel, 'r', time, safe_distance, 'b--'); grid on;
    ylabel('m'); xlabel('Time (s)'); title('Distance'); legend('Actual','Safe');

    fig_path = sprintf('C:\\Users\\Engr Andrew\\Desktop\\ACC PROJECT\\final code\\Plot_CH_%d.png', CH);
    saveas(gcf, fig_path);
    fprintf('📊 Plot saved: %s\n', fig_path);
end

fprintf('\n🎯 All simulations and plots complete!\n');

%% === HELPER FUNCTION ===
function data = extractSignal(logsout, signal_name)
    matches = find(strcmp(logsout.getElementNames(), signal_name));
    if isempty(matches)
        error(['❌ Signal "' signal_name '" not found.']);
    elseif length(matches) > 1
        warning(['⚠️ Multiple "' signal_name '" found. Using first.']);
    end
    data = logsout{matches(1)}.Values.Data;
end