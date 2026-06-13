import wandb
wandb.login()
from src.train import train_model
from src.data import *

X_train, y_train, X_test, y_test=load_data()

X_train=normalize_data(X_train)
X_test=normalize_data(X_test)

X_train=reshape_data(X_train)
X_test=reshape_data(X_test)

X_train, y_train, X_val, y_val= split_data(X_train, y_train)

y_train=one_hot(y_train,10)
y_val=one_hot(y_val,10)
y_test=one_hot(y_test,10)

#Sweep Configuration

sweep_config = {
    "method": "random",
    "metric": {
        "name": "validation_accuracy",
        "goal": "maximize"
    },
    "parameters": {

        "epochs": {
            "values": [5, 10, 15, 20]
        },

        "hidden_layers": {
            "values": [3, 4, 5, 6]
        },

        "hidden_size": {
            "values": [32, 64, 128,256]
        },

        "learning_rate": {
            "values": [1e-3, 1e-4]
        },

        "optimizer": {
            "values": [
                "sgd",
                "momentum",
                "nag",
                "rmsprop",
                "adam",
            ]
        },

        "batch_size": {
            "values": [16, 32, 64]
        },

        "initialization": {
            "values": ["random", "Xavier", "He"]
        },

        "activation": {
            "values": ["sigmoid", "tanh", "ReLU"]
        }
    }
}


def train_wandb(X_train, y_train, X_val, y_val, X_test, y_test):

    wandb.init(
        project="Fashion-MNIST Classification using a Custom Neural Network"
    )

    config = wandb.config

    neurons = [
        config.hidden_size
        for _ in range(config.hidden_layers)
    ]

    results = train_model(X_train, y_train, X_val, y_val, X_test, y_test,
        epochs=config.epochs,
        batch_size=config.batch_size,
        hidden_layers=config.hidden_layers,
        neurons=neurons,
        Initialization=config.initialization,
        activation=config.activation,
        optimizer=config.optimizer,
        learning_rate=config.learning_rate
    )

    # Log epoch-wise metrics
    for epoch in range(len(results["train_accuracies"])):

        wandb.log({

            "epoch": epoch + 1,

            # Accuracies
            "train_accuracy":
                results["train_accuracies"][epoch],

            "validation_accuracy":
                results["validation_accuracies"][epoch],

            # Losses
            "training_loss":
                results["training_losses"][epoch],

            "validation_loss":
                results["validation_losses"][epoch]
        })

        wandb.summary["test_accuracy"] = results["test_accuracy"]
        wandb.summary["test_loss"] = results["test_loss"]
    
    wandb.finish()


#Initializting Sweep

sweep_id = wandb.sweep(
    sweep_config,
    project="Fashion-MNIST Classification using a Neural Network from Scratch"
)

#Launching sweep agent

wandb.agent(
    sweep_id,
    function=lambda: train_wandb(X_train, y_train, X_val, y_val, X_test, y_test),
    count=50
)
