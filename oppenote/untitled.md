pip3 install pandas scikit-learn mlflow feast dvc[gs] google-cloud-storage

git config --global init.defaultBranch main
git config --global user.name hrmiitm
git config --global user.email hrithik999999@gmail.com


mkdir iris-mlops-pipeline
cd iris-mlops-pipeline

# Initialize Git repository
git init
    
mkdir -p data/raw data/processed features models notebooks
touch README.md .gitignore


dvc add data
# write train and run 
git add .
git commit -m "initial train v1"
dvc remote add -d gcs gs://iris-mlops-bucket-oppe1mlops/data
dvc remote list
git push
dvc push