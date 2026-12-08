function [WAVOUT, Fs, Fb, BW, Tsw] = SODAR_FMCW(R, dR, c, SF)


% in classical terms bandwidth is related to range resolution therefore,
BW   = c/(2*dR);   % bandwidth required for the range resolution
T    = 2*R/c;      % time to maximum target
Tsw  = T*SF;       % sweep time

Slope = BW/Tsw;
Fb    = Slope*T;
Fs    = BW;
Fc    = 0;
n = (0:1/Fs:Tsw-1/Fs);

WAVOUT = exp(2i*pi*(Fc*n + Slope*(n.^2)/2));
