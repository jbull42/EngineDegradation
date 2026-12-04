# CMAPSS Jet Engine Remaining Useful Life Predictor

## Project Overview

Airlines face a difficult task in maintaining their aircrafts' engines such that they can ensure the safety of their passengers while not wasting money on costly preemptive or unnecessary repairs. The purpose of this project was to develop a model which can accurately estimate the remaining useful life (RUL) of each of a fleet of aircraft turbofan engines based on a time series of sensor readings across hundreds of cycles. The model was deployed as a Streamlit application where the user may view the status of each engine, when it should be replaced by, recommendations about which planes should be grounded for repairs, as well as a calculator to demonstrate how much money the model could save an airline based on user-input values for labor cost, time to replace an engine, etc.

## Demo

Access the deployed application here: [Jet Engine RUL Predictor](https://enginedegradation-pbxtj8srly34jezm7zrhfc.streamlit.app/)

![Fleet Overview](media/fleet_overview.png)

![Maintenance Cost Calculator](media/maintenance_cost_calculator.png)

![Replacement Recommendation](media/replacement_recommendation.png)

![Savings Explorer](media/savings_explorer.png)

## Dataset

The dataset I used for this project is the Commercial Modular Aero-Propulsion System Simulation (C-MAPSS) dataset from NASA's Prognostics Center of Excellence (PCoE), which was created to support research into engine health monitoring, RUL prediction, and fault diagnosis. The data itself was generated using a simulation of a turbofan engine, the type of jet engine used on modern commercial airliners and cargo planes.

The dataset was split into four separate data subsets (FD001, FD002, FD003, and FD004), although as of yet, this project only uses FD001. FD001 was used as a baseline as it contains only one set of operating conditions and one fault mode. Below is a table describing the number of operating conditions, fault modes, training engines, and testing engines for each of the four data subsets.

| Data Subset | Operating Conditions | Fault Modes | Training Engines | Testing Engines |
| ----------- | -------------------- | ----------- | ---------------- | --------------: |
| FD001       | 1                    | 1           | 100              |             100 |
| FD002       | 6                    | 1           | 260              |             259 |
| FD003       | 1                    | 2           | 100              |             100 |
| FD004       | 6                    | 2           | 248              |             249 |

Each row of the data corresponds to one cycle of one particular engine. Thus, each row contains the engine unit number, the cycle number (also may be thought of as the current age of the engine), three operational settings, and 21 sensor readings.

## Methodology

### Preprocessing

I created box plots showing the distributions of each of the 21 sensors' readings in the data, which showed that seven of the sensors' readings remained constant throughout all engines, throughout all cycles (sensor 6 was slightly variable, but was removed nonetheless). As these readings would provide no predictive power, they were removed and not incorporated into the model.

In the raw dataset, the training data was not assigned a specific RUL value for each cycle, which could then have been used as an output label for the model. Instead, it was assumed that the cycles included for each engine in the training data constituted those engines' entire service lives, so the total useful life of a given engine could be given as the total number of cycles included in the data for that engine. It was then necessary to use these lifespan values to assign an RUL estimate for each preceding cycle.

As it is generally difficult to accurately predict remaining useful life for the first few cycles of an engine, it is common to assign a constant 'early RUL' value for all early cycles of an engine, which only decreases as the engine gets closer to the end of its life. For this project, an early RUL value of 125 was chosen. As the RUL for the last cycle of an engine is 0 and increases linearly by one for each preceding cycle, the RUL assignments for each engine look something like the graph below. While each engine's graph would look slightly different, the first total - 125 cycles for each engine were set to 125, and would then decrease linearly to zero for the rest of the engine's life.

![Example RUL Graph](media/rul_demo.png)

Upon splitting into training and validation sets, it was important to split such that for every engine, all cycles were assigned to either training or validation to prevent data leakage. This was done using scikit-learn's GroupShuffleSplit with an 80-20 training-validation split.

The training, validation, and testing sets were all transformed using scikit-learn's StandardScaler, fitted to the training set.

From here, the training and validation sets were passed through a function which converted each into a sequence of 30-cycle long windows, which would serve as the input to the model, along with an output array of values describing the RUL as calculated at the end of each window.

### Model

This project was carried out using a Keras long short-term memory neural network. The LSTM was chosen due to its strong ability to make predictions on time series data such as this, as it can recognize long range dependencies across many cycles and can model nonlinear relationships between sensor readings and degradation. More complex models like transformers may also be able to complete the same task, but would benefit from a larger dataset than I had access to for this project.

The model was trained using a grid search of all 36 possible combinations of the following parameters, such that each model contained either one or two LSTM layers, each followed by a dropout layer, followed by a dense layer, and finally a one-unit output layer. For every model, a learning rate of 0.001 and a batch size of 32 were used, and each model was trained over a maximum of 100 epochs. Below is the parameter grid used:

```python
param_grid = {
	'units': [(32,), (64,), (128,), (64,32)],
	'dense_units': [16, 32, 64],
	'dropout': [0.1, 0.2, 0.3],
}
```

Due to the nature of the problem at hand, namely predicting engine failure, it was more important that if a prediction were going to be incorrect, that it be an underestimate of RUL rather than an overestimate, as it is always preferable to spend extra money to make an unnecessary replacement than for an engine to fail catastrophically in flight. In Saxena et al. (2008), "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", the paper which released the C-MAPSS dataset, the authors introduce an asymmetric scoring function which more heavily penalizes overestimates than underestimates. This function is referred to in my code as 'NASA loss', and is given by the following equation:

$$
d_i = \widehat{RUL}_i - RUL_i
$$

$$
s_i =
\begin{cases}
e^{-d_i/13} - 1, & d_i < 0 \\
e^{d_i/10} - 1, & d_i \geq 0
\end{cases}
$$

$$
S = \sum_{i=1}^{N} s_i
\qquad
\mathcal{L}_{\text{NASA}} = \frac{1}{N} \sum_{i=1}^{N} s_i
$$

While Saxena et al. simply used NASA loss as an evaluation metric, I used it as the training loss for my model, such that the model was optimized to minimize it.

In training these models, two callbacks were used. The first has to do with the fact that the validation engines all had different lifespans, meaning that the validation loss calculated at the end of each epoch would be heavily skewed by the longest-lived engines, as they would simply have more votes with which to influence the score. To get around this, at the beginning of training, twenty random windows were chosen from each engine in the validation set, and it was these windows which were averaged across all engines at epoch end to calculate the validation NASA loss. Because each engine contributed the same amount of windows, the longevity of the engines was not a factor in determining the loss. This validation loss shows up in the code as 'val_last_window'.

The second callback was a simple early stopping callback which monitored this 'val_last_window' score for each epoch, and called off training if this score had not improved in ten epochs. The model would then be returned to the weights and biases of the epoch with the best validation score.

When training was done, each of the 36 hyperparameter combinations were ranked based on their best validation score, with the best-scoring model achieving an average NASA loss score of 1.81, a validation mean absolute error of 9.47 cycles, and a validation RMSE of 12.80.

To ensure that the top scoring models were not flukes, each of the top three best-scoring models were retrained twice, using two new seeds, and all evaluation metrics were averaged across both new runs and the original run. The hyperparameter combination was chosen based on the average NASA score across all three runs, and from those three runs, the seed with the lowest NASA score was chosen as the final model. The best model averaged a NASA score of 2.02 across all three runs, and the seed which was ultimately chosen produced a validation NASA score of 1.85. The ultimate model chosen contained 128 LSTM units, followed by a dropout layer of 0.3, and finally a dense layer with 64 units.

## Model Evaluation

The final model achieved the following results on the 100 test engines from the FD001 sub dataset. Here, the NASA score is given as the total score between all engines, and is therefore comparable to the validation scores reported earlier, only multiplied by 100. When calculating these evaluation metrics, the actual RUL values for the test engines were capped at 125 to match the value the training data was capped at.

| Metric     |  Value |
| ---------- | -----: |
| RMSE       | 14.848 |
| MAE        | 10.210 |
| R^2        |  0.863 |
| NASA Score | 311.88 |

An analysis of the economic impact of the model in the context of a fleet is given in the next section.

## Economic Analysis

The app displays information for a 100-engine, 50-aircraft fleet, such that each aircraft is assigned two engines, comprising the FD001 testing set. Thus all analysis given below regards the test engines.

As shown above, the app includes a calculator which provides the user with maintenance costs at the fleet level. There, the user is able to input six numerical values, the total labor cost per hour required to replace an engine (mechanic wage/hr \* number of mechanics), the average time required to replace an engine, the average economic value an aircraft produces per hour of flight time, the monetary cost to replace an engine, a failure premium equal to the extra costs associated with an engine failing prematurely, and a fixed interval, expressed in cycles and which will be explained in just a moment. The app uses these user inputs to calculate three cost metrics (all three formulae below are given at the engine level, so need to be multiplied by the size of the fleet to achieve the metrics given in the app):

- Fixed interval cost: The cost associated with replacing engines regularly at every xth cycle, where x is the fixed interval value given by the user and mentioned above. This can be set to any value, and a warning will be given if any of the engines will fail before the interval is reached.
  Fixed interval cost is calculated as follows:
  $$
  C_{fixed} = (C_l + A) * t_f * max(\frac{L}{i}, 1) + C_e * (max(\frac{L}{i}, 1) - 1)
  $$

Where $C_l$ is the cost of labor per hour, $A$ is the economic value of an aircraft per hour, $t_f$ is the time in hours to fix or replace an engine, $a$ is the age of the engine, $L$ is the total life of the engine (age + true RUL), $i$ is the fixed maintenance interval, and $C_e$ is the cost to replace an engine.

- Perfect foresight cost: The cost associated with replacing every engine at the cycle just before it fails. As we can only calculate this given the benefit of hindsight, this would not be included in a real-world app, but is nonetheless useful as a baseline to demonstrate the value of the prediction model. Perfect foresight cost is given as follows:
  $$
  C_{perfect} = (C_l + A) * t_f + \frac{C_e}{L}
  $$
- Model-based predictive maintenance cost: The cost associated with replacing engines based on predicted RUL as predicted by the LSTM model trained above. This cost is given as follows:
  $$
  C_{predictive} = (C_l + A) * t_f + \frac{C_e}{L} * c_m + P
  $$

$$
c_m = RUL_{true} - RUL_{predicted} + b
$$

$$
P = \begin{cases} 20,000,000 & \text{if } c_m \leq 0 \\ 0 & \text{otherwise} \end{cases}
$$

Where $c_m$ is the number of useful cycles missed due to early replacement and $P$ is a failure premium which is added if an engine fails before it is recommended to be replaced. This value is determined by the user, and defaults to $20,000,000. It is important to note that the equation for $c_m$ includes $b$, which is a safety buffer, equal to 2.326 (equal to a 99% one-sided z-score) multiplied by the test RMSE, roughly 35 cycles, such that it accounts for nearly all the possible prediction error. A buffer of this size will increase the predictive maintenance cost, as it will increase the number of missed cycles for most engines, but will greatly reduce failure premiums and the incalculable costs of an engine failing mid-flight.

The app defaults to rough estimates for each of the user-input values. Labor cost is listed at $231, for four mechanics making roughly $57/hr, time to replace an engine at 5.5 hours, aircraft economic value at $4800/hr, engine cost at $5.7M, a fixed interval of 125 cycles, and a liberal failure premium of $20M (assuming a plane is able to land safely on one working engine). At these estimates, the fixed-interval cost for the entire fleet of engines comes to roughly $376M, while the perfect foresight cost comes to roughly $5.6M. Using our LSTM and the cost model above, predictive maintenance at the given costs would come to about $123M, representing a $253M (-67.4%) saving as compared to the fixed-interval model. Also, if we consider the fixed-interval maintenance model as a baseline, the predictive model captures about 68% of the savings that the perfect foresight model achieves over fixed-interval maintenance.

Each aircraft in the fleet carries two engines, so the app recommends action to the airline on a per-aircraft basis, rather than per-engine. Each engine is assigned a health status based on its predicted RUL minus the safety buffer mentioned above, referred to hereafter as the replace in value (Healthy: ≥ 70 cycles, Watch: 55-69 cycles, Plan: 40-54 cycles, Worn: 25-39 cycles, and Critical: < 25 Cycles). The value of each engine's remaining life is calculated as its cost per cycle (engine cost / predicted total life) multiplied by its replace in value. This remaining life value is then weighed against the cost of a downtime (engine replacement) event (labor cost plus lost aircraft revenue over the replacement time).

- If an engine is critical, it must be replaced so the aircraft will be recommended to be grounded, regardless of the status of the other engine. If the other engine's remaining life is less than the cost of another future downtime event, then this engine is replaced as well. Otherwise, this engine will be allowed to return to service.
- If neither engine is critical, then both engines are replaced together only if their combined remaining life is worth less than the one downtime event needed to replace them. Otherwise, the aircraft is cleared to continue flying.

The Engine Detail section of the app allows a user to view information for a particular engine in the fleet, as well as an estimation of how accurate the model's RUL prediction is, based on how predictions for that engine have changed over time. To do this, each one of the engines 30-cycle windows are passed through the model 50 times, each time removing 30% of the model's units such that each pass of each window through the model is slightly different. From there, the 5th and 95th percentiles for predicted RUL could be calculated for each window, creating a rough 90% confidence interval. However, this band only measures the variation in the model's prediction of this engine's RUL, but does not quantify how far that prediction is likely to be from the true RUL of the engine. Thus, to account for any systematic error which may be present when predicting this engine specifically, the uncertainty band is scaled by a factor determined by the validation engines. To do this, each validation engine is run through the same process to create a 90% confidence band. Then, for each engine, it is determined how far the engine's true RUL lies from the mean of the predictions, as measured in half-lengths to the mean (if true RUL > mean, then half-length is measured as the highest prediction minus the mean, other wise it is the mean minus the lowest prediction). All these scores, as measured in half-lengths, are sorted and the 90th percentile was taken. In this case, the 90th percentile came out to 2.92, so each engine's engine detail certainty band was scaled by this factor to roughly estimate a band with a 90% chance to include the true RUL at every window.

## Technologies Used

### Languages

- Python

### Machine Learning and Data Processing

- TensorFlow/Keras: LSTM model development and training
- NumPy: numerical computations and data manipulation
- Pandas: data manipulation and preprocessing
- Scikit-learn: data preprocessing, feature scaling, and evaluation

### Visualization

- Matplotlib: data visualization
- Plotly: Interactive visualization (savings explorer)

### Deployment and Development

- Streamlit: interactive web app
- Git: version control, project hosting

## Installation and Usage

### Requirements

- Python 3.11 (TensorFlow 2.21 does not support every Python version)
- About 2 GB of disk space for TensorFlow and other dependencies

### Installation

```bash
git clone https://github.com/jbull42/EngineDegradation.git
cd EngineDegradation

python3.11 -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### Running the app

The trained model ('best_config_model.keras'), the preprocessed test data ('test.csv', 'rul.csv') and the uncertainty calibration ('calibration.json') are included in the repo, so the app can run without retraining the model:

```bash
streamlit run app.py
```

## Future Improvements

As of yet, this project serves as a baseline application with the sole intention of predicting engine failure accurately for one CMAPSS data subset. In its current form, it does not contain labels for each of the sensor readings, failure modes, or operating conditions. However, Saxena et al's paper includes labels for both the sensor readings and the operating conditions, meaning these may be added in future iterations. Adding labels for each of the sensor readings would allow for some form of feature importance calculation to be performed, which could point to which parts of the engine and which sensors should be monitored most closely or which most directly predict the failure of an engine.

As mentioned above, FD001 contains three operational settings, which were mistakenly never removed during preprocessing despite the fact that they remained constant for all engines in the subset and therefore provide no predictive power. Nonetheless, because all engines in FD001 were operated at full throttle at sea level, FD001 is obviously not a comprehensive representation of all operating conditions aircraft engines may be subjected to throughout their service lives. The other data subsets in the dataset contain engines operated at various altitudes, Mach numbers, and throttle percentages, so future work on this project would certainly include training a model which could incorporate these operating conditions into its failure predictions.

Similarly, the engines comprising subset FD001 were all assigned the same fault mode, high-pressure compressor degradation, meaning that fault mode prediction was not an issue for the current model. However, subsets FD003 and FD004 each include two fault modes, high-pressure compressor degradation and fan degradation. Unfortunately, while this fact is certain, no explicit labels are provided in the dataset for which engines suffered from each of these fault modes. Thus, it may be necessary to perform some form of unsupervised segmentation to assign failure labels to each engine, which may then be predicted by a model. If this could be done accurately, it could provide great benefit to an airline by allowing the airline to more efficiently allocate parts, time, and labor.

## References

Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). _Damage Propagation Modeling for Aircraft Engine Prognostics_. International Conference on Prognostics and Health Management (PHM). NASA Ames Research Center. https://ntrs.nasa.gov/citations/20090029214

Sahoo, B. (2020). _Data-Driven Remaining Useful Life (RUL) Prediction_.
https://doi.org/10.5281/zenodo.5890595
