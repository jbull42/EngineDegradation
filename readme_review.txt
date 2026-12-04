README REVIEW
=============
Line numbers refer to README.md as it stands now. Nothing in the README or code was changed.
I checked the claims against preprocess.ipynb, predict.ipynb, util.py, app.py, rul_grid_search.csv
and calibration.json.


-------------------------------------------------------------------------------
1. CLEARLY WRONG (fix these first)
-------------------------------------------------------------------------------

1.1  Line 129: the safety buffer has the wrong sign in the c_m formula.
     README:  c_m = RUL_true - RUL_predicted - b
     Code:    missed_cycles = true_rul - replace_in, where replace_in = predicted_rul - margin
              (app.py, build_fleet_table and the cost section)
              -> c_m = RUL_true - (RUL_predicted - b) = RUL_true - RUL_predicted + b
     The README's own text on line 135 says the buffer *increases* missed cycles, which only
     holds with +b. (Strictly, replace_in is also floored at 0, so c_m = RUL_true - max(0, RUL_pred - b).)

1.2  Line 125: the predictive cost formula charges wasted life even when the engine fails.
     README:  C = (C_l + A) t_f + (C_e / L) * c_m + P
     Code (util.calculate_predictive_maintenance_cost): wasted life is 0 for failed engines,
     i.e. (C_e / L) * max(c_m, 0). As written, a failed engine (c_m <= 0) gets a negative
     wasted-life term, which reduces its cost.

1.3  Line 133: P is hardcoded as 20,000,000 in the formula, but it is the user's
     "Failure Premium" input. Write P = failure premium if c_m <= 0, else 0, and give the
     $20M default in the text (as line 135 already does).

1.4  Line 188: "three operational settings, which were removed during preprocessing".
     They were not removed: columns 2, 3, 4 are the first three entries of feature_cols
     (preprocess.ipynb cell 13), so the model takes all three as inputs. Also, settings 1 and 2
     are not strictly constant in FD001 (tiny noise, about +/-0.009 and +/-0.0006); only
     setting 3 is exactly 100. "As mentioned above" is also wrong: settings are only
     mentioned once before, on line 32, and their removal isn't mentioned anywhere.

1.5  Line 186: "it does not contain labels for each of the sensor readings".
     The data files don't name them, but the Saxena et al. (2008) paper does (Table 2:
     T24, T30, T50, P30, Nf, Nc, Ps30, phi, ...). Better: "The data files give no sensor names;
     the names come from the paper and are not yet used in the app." The rest of the
     paragraph (feature importance) still makes sense.

1.6  Line 192: "## References" is empty. At least cite:
     - A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage Propagation Modeling for Aircraft
       Engine Run-to-Failure Simulation", PHM08, Denver CO, 2008.
     - The NASA PCoE data repository (the C-MAPSS download link).
     The Dataset section (lines 19-32) also never links to where the data can be downloaded.

1.7  Lines 68-80: the NASA loss block will probably not render on GitHub.
     It puts several equations in one $$ ... $$ block separated by blank lines. GitHub's math
     renderer treats a blank line as the end of the block, so this shows up as raw LaTeX or
     as broken pieces. Give each equation its own $$ block, or join them with \\ inside an
     aligned environment and no blank lines.


-------------------------------------------------------------------------------
2. MISLEADING OR MISSING CONTEXT
-------------------------------------------------------------------------------

2.1  Line 94 / Model Evaluation table: the test metrics use RUL capped at 125.
     predict.ipynb cell 12 does np.clip(y_test, 0, 125) before scoring. The largest true test
     RUL is 145, so some engines are scored against 125 instead of their real RUL. This is
     standard practice for C-MAPSS, but say so, because uncapped metrics would come out different.

2.2  Line 94: "comparable to the validation scores reported earlier, only multiplied by 100".
     Only roughly. Validation scores (val_last_window) average 20 *random* windows per
     validation engine. The test score uses only the *last* window of each test engine.
     These are different distributions of windows, so the x100 comparison is loose.
     (The x100 itself is right: predict.ipynb's nasa_loss returns mean * 100, which equals
     the sum over 100 engines.)

2.3  Line 135: the safety buffer is computed from the TEST RMSE, and the economic analysis
     is also run on the test engines (app.py: margin = Z_99 * rmse, rmse from true_rul).
     So the buffer is tuned on the same engines it is then evaluated on. Using the
     validation RMSE (about 12.8 for the winner) would avoid the leak. If you keep it, the
     README should at least say so. The "nearly all prediction error" claim also assumes
     roughly normal errors.

2.4  Line 137: the savings depend heavily on the 125-cycle fixed interval. Test engine
     lives (age + true RUL) are at least 141 cycles, mean ~206, so replacing every
     125 cycles throws away a lot of life. A reader may ask why 125 and not something closer
     to the shortest life (141). Worth one sentence on why 125, or showing the result at a
     second interval.
     (The dollar figures look consistent with each other: 253/376 = 67.3%, and
     253/(376 - 5.6) = 68.3%. I did not re-run the app to confirm $376M / $123M / $5.6M.)

2.5  Line 88: "the highest scoring model achieving an average NASA loss score of 1.81".
     Lower is better for the NASA score, so "highest scoring" reads backwards. Use "best" or
     "lowest-scoring". The numbers match rul_grid_search.csv (128 units, dense 64,
     dropout 0.2, seed 42: 1.809 / RMSE 12.80 / MAE 9.47).

2.6  Line 90: the numbers are right (winner 128 / dense 64 / dropout 0.3, mean 2.02 across
     seeds 42/0/1, chosen seed 42 at 1.85). Two notes:
     - It would help to say the winning config was NOT the grid-search winner (dropout 0.2
       had the best single run, but the worse average). That is the whole point of the
       re-runs and makes the section clearer.
     - "seed which was ultimately chosen produced a validation NASA score of 1.85": picking
       the best of 3 seeds on validation makes 1.85 optimistic; the 2.02 average is the
       fairer validation figure.

2.7  Lines 109 onward: the uncertainty band and its calibration are not described anywhere.
     The app shows a 90% band from MC dropout, widened by calibration.json's interval_scale
     (2.92x; raw coverage was only 47%), and the Installation section mentions
     calibration.json, but the Methodology never explains it. A short paragraph would
     help, and the 47% -> 90% calibration is a nice result to show.

2.8  The per-aircraft replacement recommendation (one of the four screenshots) is not
     explained either. util.aircraft_replacement_recommendation has clear logic (replace a
     healthy engine alongside a critical one if its remaining life is worth less than a
     future downtime event) that would fit in two or three sentences in the Economic Analysis.


-------------------------------------------------------------------------------
3. SMALL THINGS
-------------------------------------------------------------------------------

3.1  Line 117 defines $a$ (age of the engine) but no formula uses it.
3.2  Line 44 / media/rul_demo.png: the plot's y-axis says "Predicted RUL", but it shows the
     training target (true, capped RUL). early_rul_demo.py sets ylabel('Predicted RUL').
3.3  Line 54: "long range dependencies across many cycles" is a stretch with a fixed
     30-cycle window. The model only ever sees 30 cycles at a time.
3.4  Line 84: worth noting the name 'val_last_window' is historical: it scores random windows,
     not the last one. Otherwise readers who look at the code will be confused.
3.5  Line 38: "seven of the sensors' readings remained constant ... (sensor 6 was slightly
     variable)": fine, but maybe list which ones (sensors 1, 5, 6, 10, 16, 18, 19), now that
     you have the names (T2, P2, P15, epr, farB, Nf_dmd, PCNfR_dmd).
3.6  Line 56: "followed by a dense layer, and finally a one-unit output layer". You could add
     that the dense layer uses ReLU and the optimizer is Adam, since you give the other
     hyperparameters.
3.7  Line 94: "sub dataset" -> "subset" (used elsewhere in the README).
3.8  Line 5: "aircrafts' engines" -> "aircraft engines" (aircraft is its own plural).
3.9  Line 159 onward: the Installation section has no "Retraining" part (data download,
     Jupyter, running preprocess.ipynb). Fine if intentional, but then nothing in the README
     explains how to reproduce the model.


-------------------------------------------------------------------------------
4. NOT README, BUT FOUND ALONG THE WAY
-------------------------------------------------------------------------------

4.1  app.py:170: the caption says the buffer is "1.645 x model RMSE", but app.py:21 uses
     Z_99 = 2.326. The README (2.326) matches the code; the app caption is wrong.
4.2  app.py:376: the Savings Explorer fallback failure premium is 5,000,000, while the
     calculator default is 20,000,000. It's only used when the input is 0, but it's inconsistent.
4.3  predict.ipynb's nasa_loss multiplies by 100, preprocess.ipynb's and util.py's do not.
     CLAUDE.md says to keep them in sync. Intentional for reporting, but easy to trip over.
4.4  CLAUDE.md says LastWindowScore uses 5 random windows per validation engine; the code
     uses n_cuts=20 (the README's "twenty" is correct). CLAUDE.md is out of date.
