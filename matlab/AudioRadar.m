%% Audio Radar
clear all; close all;
%% Parameters
frameLength       = 512;              % samples in one frame
% Radar Parameters
SpeedWave         = 332;              % meters per secondex
CarrierFrequency  = 10e3;             % Hertz
SamplingFrequency = 44.1e3;           % Hertz
PulseDuration     = 2.95e-3;          % seconds
Bandwidth         = 3e3;              % Hertz
PulseRepInt       = frameLength/SamplingFrequency; % seconds
PulseRepFreq      = 1/PulseRepInt;    % Hertz
PulsesPerDwell    = 50;               % number of pulses
% Device Parameters
NoBits            = 16;               % number of bits
NoChannels        = 1;                % number of channels
% Application control
AppCtrl           = 1;                % 0: run simulation 1: run the speaker setup
% Waveform Parameters
SamplingTime      = 1/SamplingFrequency;                    % seconds
PulseSamples      = round(PulseDuration*SamplingFrequency); % number of samples per pulse
PulseRepSamples   = round(PulseRepInt*SamplingFrequency);   % number of samples in a PRI
np                = 0:SamplingTime:PulseDuration-SamplingTime;           % sampling vector
% Performance Parameters
Wavelength        = SpeedWave/CarrierFrequency;             % meters
PulsesPerPRI      = PulseRepInt/PulseDuration;              % number of pulses
SamplesPerPulse   = round(PulseDuration/SamplingTime);             % number of samples in Pulse
SamplesPerPRI     = round(PulsesPerPRI*SamplesPerPulse);           % number of samples in PRI
MaimumRange       = SpeedWave*PulseRepInt/2;                % maximum range in meters
MaximumDoppler    = PulseRepFreq/2;                         % maximum Doppler in hertz
MaximumVelocity   = MaximumDoppler*Wavelength/2;            % meters per second
% Simulation Parameters
TargetRange       = 2;                                      % meters
TargetVelocity    = 1/4;                                    % meters per second
TargetDoppler     = 2*TargetVelocity/Wavelength;            % Hertz

%% Generate the LFM pulses over the PRIs

% Step 1: Generate the LFM pulse
TxLFM = cos(2*pi*CarrierFrequency*np + pi*Bandwidth/PulseDuration*np.^2).';

% Step 2: Generate required number of pulses
TxLFMRep = TxLFM*ones(1, PulsesPerDwell);

% Step 3: Append zeros to generate the Sweep or PRI
TxPulseRepInt = [TxLFM; zeros(SamplesPerPRI-SamplesPerPulse, 1)];
TxSignal = TxPulseRepInt(:);

%% Initialize variables for signal processing and results
% the range Doppler map
RDmap = randn(SamplesPerPRI, PulsesPerDwell);

% Step 1: player and recorder initialization
TxObj = audioDeviceWriter(SamplingFrequency, "BufferSize",frameLength);
RxObj = audioDeviceReader(SamplingFrequency, "SamplesPerFrame",frameLength);

%TxObj = audioplayer(TxSignal, SamplingFrequency);
%RxObj = audiorecorder(SamplingFrequency, NoBits, NoChannels);
%TxObj.TimerPeriod = PulseRepInt;
%RxObj.TimerPeriod = PulseRepInt;

for iN = 1:10
    if(AppCtrl == 1)

        % Step 2: Play and record step through
        play(TxObj);
        record(RxObj);

        % Step 3: Get the signal
        RxSignal = double(getaudiodata(RxObj, 'int16'))/2^(NoBits-1);

        % Step 4: Process the signal
        figure(1);
        plot(TxSignal); hold on; plot(RxSignal); hold off;


    else
        %% ---------- OR -------------
        %% Setup environment to simulate a target subject
        % the target subject has a range and a Doppler


    end
end
%% Do Radar Processing


%% Results
% Parameters
SamplesFFT = 512;
% 1. The LFM frequency response
figure(1);
plot(SamplingFrequency*(0:SamplesFFT-1)/SamplesFFT, 10*log10(abs(fft(TxLFM, SamplesFFT)))); grid on;
xlabel('Frequnecy (Hz)'); ylabel('Magnitude |X(\omega)  |');

figure(2);
plot(TxLFM); grid on;
xlabel('time'); ylabel('Amplitude');
