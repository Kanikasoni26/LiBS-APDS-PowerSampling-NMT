# Results

The result files of the reported run (Hindi → English, first 540 FLORES-200 devtest sentences) will be
added here. The results table is in the main README.

Running `python run_experiment.py` writes these files to `LiBS_results/`:

* `results_table_hi-en_<N>sent.csv`: main results table
* `significance_hi-en_<N>sent.csv`: pairwise significance tests
* `results_hi-en_<N>sent.txt`: all translations per sentence
* `chart_quality_*.png`, `chart_offtarget_speed_*.png`, `chart_convergence_*.png`: charts
* `checkpoint_hi-en_fast.json`: raw translations (`--report_only` rebuilds everything from it)
