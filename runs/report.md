| Estimator | n | MAE kcal | MAE % of mean | median APE % | MAE kcal (shared n) |
|---|---:|---:|---:|---:|---:|
| rgb | 507 | 46.7 | 18.3 | 15.3 |  |
| rgb_vol | 507 | 47.6 | 18.6 | 16.7 |  |
| rgbd | 507 | 46.1 | 18.0 | 15.8 |  |
| rgbd_vol | 507 | 46.4 | 18.2 | 15.6 |  |

Paper (Nutrition5k test set, Table 3):

- always predict the mean: 150.8 kcal / 60.2 %
- 2D direct prediction: 70.6 kcal / 26.1 %
- depth as 4th channel: 47.6 kcal / 18.8 %
- volume scalar: 41.3 kcal / 16.5 %
- humans, non-nutritionists: 53.0 % (paper, Sec. 5)
- humans, nutritionists: 41.0 % (paper, Sec. 5)
