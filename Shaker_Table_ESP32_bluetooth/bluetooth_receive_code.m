clear; clc; close all;

deviceName     = "ESP32_MPU6050"; 
serviceUUID    = "12345678-1234-1234-1234-123456789001";
characteristicUUID = "12345678-1234-1234-1234-123456789002";

fprintf('Searching for BLE device "%s"... ', deviceName);
try
    esp32 = ble(deviceName);
    fprintf('Connected successfully!\n');
catch ME
    error('Could not connect to ESP32. Ensure Bluetooth is ON and the device is powered.');
end

% Set up the BLE characteristic once OUTSIDE the loop for speed
try
    bleChar = characteristic(esp32, serviceUUID, characteristicUUID);
catch ME
    error('Could not locate the specified BLE Service or Characteristic. Check your UUIDs.');
end

figure('Name', 'ESP32 Shaker Table MPU6050 Data', 'NumberTitle', 'off');
hPlotX = animatedline('Color', 'r', 'LineWidth', 1.5, 'DisplayName', 'X-axis');
hPlotY = animatedline('Color', 'g', 'LineWidth', 1.5, 'DisplayName', 'Y-axis');
hPlotZ = animatedline('Color', 'b', 'LineWidth', 1.5, 'DisplayName', 'Z-axis');
grid on; xlabel('Samples'); ylabel('Acceleration (m/s^2)');
title('Real-Time MPU6050 Accelerometer Stream');
legend('Location', 'northwest');

maxSamples = 500;
sampleIdx = 1;

fprintf('Reading data stream. Close the figure window to stop early.\n');

while sampleIdx <= maxSamples && ishandle(hPlotX)
    try
        % Read raw byte array from characteristic using correct MATLAB syntax
        data = read(bleChar);

        if ~isempty(data)
            % Convert raw bytes to character string
            charData = char(data);

            % Parse the comma-separated text line: [Ax, Ay, Az]
            parsedData = sscanf(charData, '%f,%f,%f');

            % Verify we successfully extracted exactly 3 numerical elements
            if length(parsedData) == 3
                ax = parsedData(1);
                ay = parsedData(2);
                az = parsedData(3);

                % Update real-time plots
                addpoints(hPlotX, sampleIdx, ax);
                addpoints(hPlotY, sampleIdx, ay);
                addpoints(hPlotZ, sampleIdx, az);

                % Keep plot window sliding with the timeline
                if sampleIdx > 100
                    xlim([sampleIdx-100, sampleIdx+5]);
                else
                    xlim([1, 105]);
                end
                drawnow; % Instantly refresh visual screen

                sampleIdx = sampleIdx + 1;
            end
        end
    catch ME
        warning('Packet dropped or error reading BLE data: %s', ME.message);
    end

    % Match ESP32 sample interval slightly (20ms -> 50Hz)
    pause(0.01); 
end

fprintf('\nStream finished. Cleaning up connection.\n');
clear esp32;
