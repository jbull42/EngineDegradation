import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

early_rul = 125

x = np.arange(200)
y_early = np.ones(len(x) - early_rul) * early_rul
y_late = np.arange(early_rul - 1, -1, -1)
y = np.append(y_early, y_late)

plt.plot(x, y)

plt.title('Example RUL Graph')
plt.xlabel('Cycle')
plt.ylabel('Predicted RUL')
plt.savefig('media/rul_demo.png')
plt.show()
