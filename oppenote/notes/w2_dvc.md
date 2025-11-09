# Data Version Control(DVC) - Git for data

- Good For Smaller datasets

```bash
git config --global init.defaultBranch main
git config --global user.name "hrmiitm"
git config --global user.email "hrithik999999@gmail.com"

git init

touch README.md requirements.txt train.py
mkdir data

dvc add data
# write train and run 
git add .
git commit -m "initial train v1"

# add new data--> train --> run
dvc add data
git add .
git commit -m "training with v2 data


# repeat as much you want
...
...

git checkout v2_shasum
dvc checkout



```
