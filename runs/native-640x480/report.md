| Estimator | n | MAE kcal | MAE % of mean | median APE % | MAE kcal (shared n) |
|---|---:|---:|---:|---:|---:|
| rgb | 507 | 42.5 | 16.6 | 12.9 |  |
| rgb_vol | 507 | 42.7 | 16.7 | 13.1 |  |
| rgbd | 507 | 41.4 | 16.2 | 13.1 |  |
| rgbd_vol | 507 | 41.7 | 16.3 | 13.5 |  |

Paper (Nutrition5k test set, Table 3):

- always predict the mean: 150.8 kcal / 60.2 %
- 2D direct prediction: 70.6 kcal / 26.1 %
- depth as 4th channel: 47.6 kcal / 18.8 %
- volume scalar: 41.3 kcal / 16.5 %
- humans, non-nutritionists: 53.0 % (paper, Sec. 5)
- humans, nutritionists: 41.0 % (paper, Sec. 5)
