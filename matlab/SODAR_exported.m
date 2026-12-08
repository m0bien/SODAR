classdef SODAR_exported < matlab.apps.AppBase
    %SODAR_EXPORTED SOund Detection And Ranging
    %   The purpose of this app is to demontrate various Radar design
    %   concepts for audience willing to learn about basics of Radar
    %   Systems. 
    %   The app simulates a Radar using sound generated from speakers and
    %   captured by microphone. Modulated pulsed and FMCW waveforms can be
    %   generated, and user can select bandwidth, and carrier frequency of
    %   the waveform. The echos of transmitted waveforms are received via
    %   microphone and are processed. The output is displayed in form of
    %   Range-Doppler Map. 
    %   User can change different parameters to see the effect on the
    %   results, with the beleive that a better understanding of concepts
    %   will result. 

    % Properties that correspond to app components
    properties (Access = public)
        UIFigure                  matlab.ui.Figure
        RunningLamp               matlab.ui.control.Lamp
        RunningLampLabel          matlab.ui.control.Label
        CloseButton               matlab.ui.control.Button
        SoundDetectionandRangingAppSODARLabel  matlab.ui.control.Label
        TabGroup                  matlab.ui.container.TabGroup
        SetupTab                  matlab.ui.container.Tab
        PulsesinCPISpinner        matlab.ui.control.Spinner
        PulsesinCPISpinnerLabel   matlab.ui.control.Label
        BandWidthSpinner          matlab.ui.control.Spinner
        BandWidthSpinnerLabel     matlab.ui.control.Label
        CarrierFreqSpinner        matlab.ui.control.Spinner
        CarrierFreqSpinnerLabel   matlab.ui.control.Label
        FrameLengthDropDown       matlab.ui.control.DropDown
        FrameLengthDropDownLabel  matlab.ui.control.Label
        DefaultButton             matlab.ui.control.Button
        UseTab                    matlab.ui.container.Tab
        MTIfilterCheckBox         matlab.ui.control.CheckBox
        OperatePanel              matlab.ui.container.Panel
        StopButton                matlab.ui.control.Button
        StartButton               matlab.ui.control.Button
        DisplayModesButtonGroup   matlab.ui.container.ButtonGroup
        DopplerButton             matlab.ui.control.RadioButton
        RangeButton               matlab.ui.control.RadioButton
        RangeDopplerButton        matlab.ui.control.RadioButton
        InfoTab                   matlab.ui.container.Tab
        UITable                   matlab.ui.control.Table
        UIAxes                    matlab.ui.control.UIAxes
    end

    
    properties (Access = public)
        frameLength 
        % Radar Parameters
        SpeedWave 
        CarrierFrequency 
        SamplingFrequency 
        PulseDuration 
        Bandwidth  
        PulsesPerDwell 
        % Device Parameters
        NoBits         
        NoChannels     
        % Derived Parameters
        PulseRepInt
        PulseRepFreq
        SamplingTime
        PulseSamples
        PulseRepSamples
        Wavelength
        PulsesPerPRI
        SamplesPerPRI
        MaximumRange
        MaximumDoppler
        MaximumVelocity
        % Tx Signal Parameters
        TxLFM
        TxPulseRepInt
        TxSignal
        % Processing Parameters
        RDMap
        np
        % sound card
        TxObj
        RxObj
        % Processin loop parameters
        StopLoop
        
    end
    
    methods (Access = public)
        
        function results = InitializeVariables(app)
            app.frameLength       = 512;              % samples in one frame
            % Radar Parameters
            app.SpeedWave         = 332;              % meters per second
            app.CarrierFrequency  = 10e3;             % Hertz
            app.SamplingFrequency = 44.1e3;           % Hertz
            app.PulseDuration     = 2.95e-3;          % seconds
            app.Bandwidth         = 3e3;              % Hertz
            app.PulsesPerDwell    = 20+1;               % number of pulses
            % Device Parameters
            app.NoBits            = 16;               % number of bits
            app.NoChannels        = 1;                % number of channels
            % derived parameters
            app.PulseRepInt       = app.frameLength/app.SamplingFrequency; % seconds
            app.PulseRepFreq      = 1/app.PulseRepInt;    % Hertz
            app.SamplingTime      = 1/app.SamplingFrequency;                    % seconds
            app.PulseSamples      = round(app.PulseDuration*app.SamplingFrequency); % number of samples per pulse
            app.PulseRepSamples   = round(app.PulseRepInt*app.SamplingFrequency);   % number of samples in a PRI
            app.np                = 0:app.SamplingTime:app.PulseDuration-app.SamplingTime;           % sampling vector
            % Performance Parameters
            app.Wavelength        = app.SpeedWave/app.CarrierFrequency;             % meters
            app.PulsesPerPRI      = app.PulseRepInt/app.PulseDuration;              % number of pulses
            app.SamplesPerPRI     = round(app.PulsesPerPRI*app.PulseSamples);           % number of samples in PRI
            app.MaximumRange      = app.SpeedWave*app.PulseRepInt/2;                % maximum range in meters
            app.MaximumDoppler    = app.PulseRepFreq/2;                         % maximum Doppler in hertz
            app.MaximumVelocity   = app.MaximumDoppler*app.Wavelength/2;            % meters per second
            % Generate the LFM pulses over the PRIs
            % Step 1: Generate the LFM pulse
            GenerateTxSignal(app);
            % Matrix to store range-Doppler data
            app.RDMap    = zeros(app.SamplesPerPRI, app.PulsesPerDwell);
            
            % initialize app data
            app.UITable.Data = {app.frameLength; app.CarrierFrequency; app.Bandwidth; app.PulsesPerDwell};
            app.FrameLengthDropDown.Value = num2str(app.frameLength);
            app.CarrierFreqSpinner.Value = app.CarrierFrequency;
            app.BandWidthSpinner.Value = app.Bandwidth;
            app.PulsesinCPISpinner.Value = app.PulsesPerDwell;
            
            % Sound card varibles 
            app.TxObj = audioDeviceWriter(app.SamplingFrequency, "BufferSize",app.frameLength);
            app.RxObj = audioDeviceReader(app.SamplingFrequency, "SamplesPerFrame",app.frameLength);
            % Q1: where to display the status of the audio devices? 

            app.StopLoop = 0;
            app.RunningLamp.Color = [0.5, 0.5, 0.5];

            results = 1;
        end
        
        function results = updateTable(app)
            app.UITable.Data = {app.frameLength; app.CarrierFrequency; app.Bandwidth; app.PulsesPerDwell};
            results = 1;
        end
        
    end
    
    methods (Access = private)
        
        function results = GenerateTxSignal(app)
            % Step 1: Generate the LFM pulse
            app.TxLFM = cos(2*pi*app.CarrierFrequency*app.np + pi*app.Bandwidth/app.PulseDuration*app.np.^2).';
            % Step 2: Append zeros to generate the Sweep or PRI
            app.TxPulseRepInt = [app.TxLFM; zeros(app.SamplesPerPRI-app.PulseSamples, 1)];
            app.TxSignal = app.TxPulseRepInt(:);
            
        end
    end
    

    % Callbacks that handle component events
    methods (Access = private)

        % Code that executes after component creation
        function startupFcn(app)
            % SODAR app design variables
            %% Parameters
            InitializeVariables(app);
            updateTable(app);
 
        end

        % Button pushed function: DefaultButton
        function DefaultButtonPushed(app, event)
            InitializeVariables(app);
            updateTable(app);

        end

        % Value changed function: FrameLengthDropDown
        function FrameLengthDropDownValueChanged(app, event)
            value = app.FrameLengthDropDown.Value;
            app.frameLength = int32(str2double(value));
            updateTable(app);
        end

        % Value changed function: CarrierFreqSpinner
        function CarrierFreqSpinnerValueChanged(app, event)
            value = app.CarrierFreqSpinner.Value;
            app.CarrierFrequency = (value);
            updateTable(app);

        end

        % Value changed function: BandWidthSpinner
        function BandWidthSpinnerValueChanged(app, event)
            value = app.BandWidthSpinner.Value;
            app.Bandwidth = (value);
            updateTable(app);

        end

        % Value changed function: PulsesinCPISpinner
        function PulsesinCPISpinnerValueChanged(app, event)
            value = app.PulsesinCPISpinner.Value;
            app.PulsesPerDwell = (value)+1;
            updateTable(app);

        end

        % Button pushed function: CloseButton
        function CloseButtonPushed(app, event)
            % add in the application close function
            release(app.TxObj);
            release(app.RxObj);
            close(app.UIFigure);
        end

        % Button pushed function: StartButton
        function StartButtonPushed(app, event)
            app.RunningLamp.Color = [0, 1, 0];
            CountLoop = 0;
            app.StopLoop = 0;
            GenerateTxSignal(app);
            while(app.StopLoop ~= 1)
                % loop the counter to display the CPI result
                CountLoop = CountLoop + 1;
                remCPI = rem(CountLoop, app.PulsesPerDwell);
                idxCPI = app.PulsesPerDwell - remCPI;
                % Transmit the audio signal
                step(app.TxObj, app.TxSignal);
                % receive the audio signal
                [RxSignal, OverRunFlag] = step(app.RxObj);

                %% FMCW processing
                RxCorrSig = ifft(fft(RxSignal(:).*fft([1 -1], app.frameLength)).*conj(fft(app.TxSignal(:))));
                app.RDMap(:, idxCPI) = RxCorrSig(:);
                if(remCPI == 0)
                    if(app.MTIfilterCheckBox.Value == 1)
                        app.RDMap = app.RDMap(:, 1:end-1) - app.RDMap(:, 2:end);
                    end
                    RDMapt = abs(fft(app.RDMap(:, 1:end-1).'));
                    RDMapt = RDMapt(1:end/2, :);
                    if(app.RangeDopplerButton.Value == true)
                        %[~, maxIdx] = max(RDMapt(1, :));
                        maxIdx = 0;
                        imagesc(app.UIAxes, app.SpeedWave*app.SamplingTime*(0:((app.frameLength))-1)/2, -app.PulseRepFreq/2:app.PulseRepFreq/2, circshift(RDMapt, -maxIdx, 2));
                        xlabel(app.UIAxes, "Range"); ylabel(app.UIAxes, "Doppler");
                        title(app.UIAxes, "Range-Doppler Map");
                        drawnow;
                    end
                    if(app.RangeButton.Value == true)
                        % think about a matrix plot with time evolution of
                        % Range
                        plot(app.UIAxes, app.SpeedWave*app.SamplingTime*(0:(app.frameLength-1))/2, sum(abs(app.RDMap), 2)/(app.frameLength));
                        xlabel(app.UIAxes, "time"); ylabel(app.UIAxes, "Range"); 
                        title(app.UIAxes, "Range-time map")
                        drawnow;
                    end
                    if(app.DopplerButton.Value == true)
                        % think about matrix plot with time evolution of
                        % Doppler
                        plot(app.UIAxes, -1/4:1/app.PulsesPerDwell:1/4-1/app.PulsesPerDwell, sum(RDMapt, 2)/app.PulsesPerDwell);
                        xlabel(app.UIAxes, "time"); ylabel(app.UIAxes, "Doppler");
                        title(app.UIAxes, "Doppler-Time map");
                        drawnow;
                    end
                    if(OverRunFlag == 1)
                        app.RunningLamp.Color = [1, 0, 0];
                    end
                end
            end
        end

        % Button pushed function: StopButton
        function StopButtonPushed(app, event)
            app.StopLoop = 1;
            app.RunningLamp.Color = [0.5, 0.5, 0.5];

        end
    end

    % Component initialization
    methods (Access = private)

        % Create UIFigure and components
        function createComponents(app)

            % Create UIFigure and hide until all components are created
            app.UIFigure = uifigure('Visible', 'off');
            app.UIFigure.Color = [0.302 0.7451 0.9333];
            app.UIFigure.Position = [100 100 735 504];
            app.UIFigure.Name = 'MATLAB App';

            % Create UIAxes
            app.UIAxes = uiaxes(app.UIFigure);
            title(app.UIAxes, 'Plots are displayed here')
            xlabel(app.UIAxes, 'Range or Time')
            ylabel(app.UIAxes, 'Doppler or Range')
            zlabel(app.UIAxes, 'Z')
            app.UIAxes.PlotBoxAspectRatio = [1.37116564417178 1 1];
            app.UIAxes.XTick = [0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1];
            app.UIAxes.XGrid = 'on';
            app.UIAxes.YGrid = 'on';
            app.UIAxes.Position = [9 65 495 381];

            % Create TabGroup
            app.TabGroup = uitabgroup(app.UIFigure);
            app.TabGroup.Position = [503 65 218 361];

            % Create SetupTab
            app.SetupTab = uitab(app.TabGroup);
            app.SetupTab.Title = 'Setup';
            app.SetupTab.BackgroundColor = [0.4 0.749 0.9294];

            % Create DefaultButton
            app.DefaultButton = uibutton(app.SetupTab, 'push');
            app.DefaultButton.ButtonPushedFcn = createCallbackFcn(app, @DefaultButtonPushed, true);
            app.DefaultButton.BackgroundColor = [0 0.4471 0.7412];
            app.DefaultButton.FontWeight = 'bold';
            app.DefaultButton.FontColor = [1 1 1];
            app.DefaultButton.Position = [59 299 100 23];
            app.DefaultButton.Text = 'Default';

            % Create FrameLengthDropDownLabel
            app.FrameLengthDropDownLabel = uilabel(app.SetupTab);
            app.FrameLengthDropDownLabel.HorizontalAlignment = 'right';
            app.FrameLengthDropDownLabel.Position = [6 255 80 22];
            app.FrameLengthDropDownLabel.Text = 'Frame Length';

            % Create FrameLengthDropDown
            app.FrameLengthDropDown = uidropdown(app.SetupTab);
            app.FrameLengthDropDown.Items = {'128', '256', '512', '1024', '2048', '4096'};
            app.FrameLengthDropDown.ValueChangedFcn = createCallbackFcn(app, @FrameLengthDropDownValueChanged, true);
            app.FrameLengthDropDown.Position = [101 255 100 22];
            app.FrameLengthDropDown.Value = '512';

            % Create CarrierFreqSpinnerLabel
            app.CarrierFreqSpinnerLabel = uilabel(app.SetupTab);
            app.CarrierFreqSpinnerLabel.HorizontalAlignment = 'right';
            app.CarrierFreqSpinnerLabel.Position = [13 217 73 22];
            app.CarrierFreqSpinnerLabel.Text = 'Carrier Freq.';

            % Create CarrierFreqSpinner
            app.CarrierFreqSpinner = uispinner(app.SetupTab);
            app.CarrierFreqSpinner.Step = 1000;
            app.CarrierFreqSpinner.Limits = [1000 15000];
            app.CarrierFreqSpinner.ValueChangedFcn = createCallbackFcn(app, @CarrierFreqSpinnerValueChanged, true);
            app.CarrierFreqSpinner.Position = [101 217 100 22];
            app.CarrierFreqSpinner.Value = 10000;

            % Create BandWidthSpinnerLabel
            app.BandWidthSpinnerLabel = uilabel(app.SetupTab);
            app.BandWidthSpinnerLabel.HorizontalAlignment = 'right';
            app.BandWidthSpinnerLabel.Position = [21 180 65 22];
            app.BandWidthSpinnerLabel.Text = 'BandWidth';

            % Create BandWidthSpinner
            app.BandWidthSpinner = uispinner(app.SetupTab);
            app.BandWidthSpinner.Step = 1000;
            app.BandWidthSpinner.Limits = [1000 10000];
            app.BandWidthSpinner.ValueChangedFcn = createCallbackFcn(app, @BandWidthSpinnerValueChanged, true);
            app.BandWidthSpinner.Position = [101 180 100 22];
            app.BandWidthSpinner.Value = 3000;

            % Create PulsesinCPISpinnerLabel
            app.PulsesinCPISpinnerLabel = uilabel(app.SetupTab);
            app.PulsesinCPISpinnerLabel.HorizontalAlignment = 'right';
            app.PulsesinCPISpinnerLabel.Position = [9 143 77 22];
            app.PulsesinCPISpinnerLabel.Text = 'Pulses in CPI';

            % Create PulsesinCPISpinner
            app.PulsesinCPISpinner = uispinner(app.SetupTab);
            app.PulsesinCPISpinner.Step = 10;
            app.PulsesinCPISpinner.Limits = [10 250];
            app.PulsesinCPISpinner.ValueChangedFcn = createCallbackFcn(app, @PulsesinCPISpinnerValueChanged, true);
            app.PulsesinCPISpinner.Position = [101 143 100 22];
            app.PulsesinCPISpinner.Value = 50;

            % Create UseTab
            app.UseTab = uitab(app.TabGroup);
            app.UseTab.Title = 'Use';
            app.UseTab.BackgroundColor = [0.4 0.749 0.9294];

            % Create DisplayModesButtonGroup
            app.DisplayModesButtonGroup = uibuttongroup(app.UseTab);
            app.DisplayModesButtonGroup.Title = 'Display Modes';
            app.DisplayModesButtonGroup.BackgroundColor = [0.302 0.7451 0.9333];
            app.DisplayModesButtonGroup.Position = [24 229 169 93];

            % Create RangeDopplerButton
            app.RangeDopplerButton = uiradiobutton(app.DisplayModesButtonGroup);
            app.RangeDopplerButton.Text = 'Range-Doppler';
            app.RangeDopplerButton.Position = [11 47 104 22];
            app.RangeDopplerButton.Value = true;

            % Create RangeButton
            app.RangeButton = uiradiobutton(app.DisplayModesButtonGroup);
            app.RangeButton.Text = 'Range';
            app.RangeButton.Position = [11 25 57 22];

            % Create DopplerButton
            app.DopplerButton = uiradiobutton(app.DisplayModesButtonGroup);
            app.DopplerButton.Text = 'Doppler';
            app.DopplerButton.Position = [11 3 65 22];

            % Create OperatePanel
            app.OperatePanel = uipanel(app.UseTab);
            app.OperatePanel.Title = 'Operate';
            app.OperatePanel.BackgroundColor = [0.302 0.7451 0.9333];
            app.OperatePanel.Position = [24 117 169 103];

            % Create StartButton
            app.StartButton = uibutton(app.OperatePanel, 'push');
            app.StartButton.ButtonPushedFcn = createCallbackFcn(app, @StartButtonPushed, true);
            app.StartButton.BackgroundColor = [0 0.4471 0.7412];
            app.StartButton.FontWeight = 'bold';
            app.StartButton.FontColor = [1 1 1];
            app.StartButton.Position = [35 40 100 23];
            app.StartButton.Text = 'Start';

            % Create StopButton
            app.StopButton = uibutton(app.OperatePanel, 'push');
            app.StopButton.ButtonPushedFcn = createCallbackFcn(app, @StopButtonPushed, true);
            app.StopButton.BackgroundColor = [0.9882 0.5137 0.5137];
            app.StopButton.FontWeight = 'bold';
            app.StopButton.FontColor = [1 0 0];
            app.StopButton.Position = [35 9 100 23];
            app.StopButton.Text = 'Stop';

            % Create MTIfilterCheckBox
            app.MTIfilterCheckBox = uicheckbox(app.UseTab);
            app.MTIfilterCheckBox.Text = 'MTI-filter';
            app.MTIfilterCheckBox.Position = [27 86 70 22];

            % Create InfoTab
            app.InfoTab = uitab(app.TabGroup);
            app.InfoTab.Title = 'Info';
            app.InfoTab.BackgroundColor = [0.4 0.749 0.9294];

            % Create UITable
            app.UITable = uitable(app.InfoTab);
            app.UITable.ColumnName = {'Property'; 'Value'};
            app.UITable.RowName = {'Frame Len'; 'Carrier Freq'; 'Bandwidth'; 'Pulses Per CPI'; ''};
            app.UITable.ColumnEditable = [false true];
            app.UITable.Position = [6 63 195 259];

            % Create SoundDetectionandRangingAppSODARLabel
            app.SoundDetectionandRangingAppSODARLabel = uilabel(app.UIFigure);
            app.SoundDetectionandRangingAppSODARLabel.FontSize = 22;
            app.SoundDetectionandRangingAppSODARLabel.FontWeight = 'bold';
            app.SoundDetectionandRangingAppSODARLabel.Position = [152 464 474 29];
            app.SoundDetectionandRangingAppSODARLabel.Text = 'Sound Detection and Ranging App (SODAR)';

            % Create CloseButton
            app.CloseButton = uibutton(app.UIFigure, 'push');
            app.CloseButton.ButtonPushedFcn = createCallbackFcn(app, @CloseButtonPushed, true);
            app.CloseButton.BackgroundColor = [1 1 1];
            app.CloseButton.FontSize = 18;
            app.CloseButton.FontWeight = 'bold';
            app.CloseButton.FontColor = [1 0 0];
            app.CloseButton.Position = [550 14 129 44];
            app.CloseButton.Text = 'Close';

            % Create RunningLampLabel
            app.RunningLampLabel = uilabel(app.UIFigure);
            app.RunningLampLabel.HorizontalAlignment = 'right';
            app.RunningLampLabel.Position = [430 25 49 22];
            app.RunningLampLabel.Text = 'Running';

            % Create RunningLamp
            app.RunningLamp = uilamp(app.UIFigure);
            app.RunningLamp.Position = [494 25 20 20];

            % Show the figure after all components are created
            app.UIFigure.Visible = 'on';
        end
    end

    % App creation and deletion
    methods (Access = public)

        % Construct app
        function app = SODAR_exported

            runningApp = getRunningApp(app);

            % Check for running singleton app
            if isempty(runningApp)

                % Create UIFigure and components
                createComponents(app)

                % Register the app with App Designer
                registerApp(app, app.UIFigure)

                % Execute the startup function
                runStartupFcn(app, @startupFcn)
            else

                % Focus the running singleton app
                figure(runningApp.UIFigure)

                app = runningApp;
            end

            if nargout == 0
                clear app
            end
        end

        % Code that executes before app deletion
        function delete(app)

            % Delete UIFigure when app is deleted
            delete(app.UIFigure)
        end
    end
end