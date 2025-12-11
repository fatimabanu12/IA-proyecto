import joblib
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

data = joblib.load("modelo_recomendador.pkl")
clf = data["clf"]
cols = data["cols"]

plt.figure(figsize=(20,10))
plot_tree(clf, feature_names=cols, class_names=["no", "si"], filled=True)
plt.savefig("arb.png")
plt.close
