import matplotlib.pyplot as plt
from data_loader import dataLoader

def visualization(df):
    counts = df["Class"].value_counts()
    plt.bar(counts.index,counts.values)
    plt.title("Fraud vs Normal")
    plt.xlabel("Transaction Type")
    plt.ylabel("Count")
    plt.show()

    plt.hist(df["Amount"], bins = 50) 
    plt.title("Transaction Amount Distribution")
    plt.xlabel("Transaction Amount")
    plt.ylabel("Frequency")
    plt.xlim(0,2500) 
    plt.show()

    fraudDF = df[df["Class"] == 1]  
    time = fraudDF["Time"] / 3600  
    plt.hist(time,bins = 48)
    plt.title("Fraud Transactions by Time")
    plt.xlabel("Time")
    plt.ylabel("Fraud Count")
    plt.show()

    df.corr()["Class"].sort_values().plot(kind="bar")

    plt.title("Feature Correlation with Fraud (Class)")
    plt.xlabel("Features")
    plt.ylabel("Correlation Value")