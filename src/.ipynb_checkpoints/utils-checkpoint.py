import matplotlib.pyplot as plt
import seaborn as sns

def plot_loss(history):
    plt.plot(history.history['loss'], label='Entraînement')
    plt.plot(history.history['val_loss'], label='Validation')
    plt.title("Courbe de perte (MSE)")
    plt.xlabel("Époques")
    plt.ylabel("Erreur quadratique moyenne")
    plt.legend()
    plt.show()

def plot_correlation(data):
    plt.figure(figsize=(9,7))
    sns.heatmap(data.corr(), annot=True, cmap='coolwarm', fmt=".2f", square=True)
    plt.title("Matrice de corrélation")
    plt.show()
