screen -S mlflow_execution
    screen -list
    ctrl+A CTRL+d
screen -list
screen -R mlflow_execution -> reattach
    pip install mlflow
    mlflow server --host 0.0.0.0 --port 8100 --allowed-hosts "*"
    Search --> VPC newtoworks --> Firewall --> Firewall Policies
        Create a Firewall rule
            name: allow-mlflow-2
            targets: all instances
            ip4ranges: 0.0.0.0/0

            tcp: 8100,80,8080
            