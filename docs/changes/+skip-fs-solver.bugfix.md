Run health no longer scans a restart's implicit free-surface solver fields (`fs_*`), as it already did not scan ROMS' barotropic work arrays, so they are not reported as negative concentrations.
