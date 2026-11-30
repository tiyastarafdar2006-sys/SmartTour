# Figure 3 Bug Report

Cause: the original plotting code iterated LOSO and LTSO CSV files independently and plotted each frame by row position. It set y labels from the LOSO frame only, then plotted the LTSO frame against the same position index. If model ordering differed or a row was absent, the orange series could appear attached to the wrong model.

Fix: Figure 3 now uses explicit model-name merges and one common model order for LOSO and LTSO. The plotted values are read from the corresponding pooled R-squared CSV rows.
