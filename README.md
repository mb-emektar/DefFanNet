# FanNet: A mesh convolution operator for learning dense maps
By Güneş Sucu, Sinan Kalkan, Yusuf Sahillioğlu. (Computers & Graphics)

In this work, we introduce a fast, simple and novel mesh convolution operator for learning dense shape correspondences. Instead of calculating weights between nodes, we explicitly aggregate node features by serializing neighboring vertices in a fan-shaped order. Thereafter, we use a fully connected layer to encode vertex features combined with the local neighborhood information. Finally, we feed the resulting features into the multi-resolution functional maps module to acquire the final maps. We demonstrate that our method works well in both supervised and unsupervised settings, and can be applied to isometric shapes with arbitrary triangulation and resolution. We evaluate the proposed method on two widely-used benchmark datasets, FAUST and SCAPE. Our results show that FanNet runs significantly faster and provides on-par or better performance than the related state-of-the-art shape correspondence methods.

<img width="785" height="282" alt="pipeline" src="https://github.com/user-attachments/assets/db5fd11b-935a-404b-aea5-79876bc21ef2" />

## Link
[Paper](https://authors.elsevier.com/a/1lg0T_2EOxRGB1)

## Citation
```bibtex
@article{sucu2025fannet,
  title={FanNet: A mesh convolution operator for learning dense maps},
  author={Sucu, G{\"u}ne{\c{s}} and Kalkan, Sinan and Sahillio{\u{g}}lu, Yusuf},
  journal={Computers & Graphics},
  pages={104320},
  year={2025},
  publisher={Elsevier}
}
```

## Classification Task
This experiment classifies meshes from the SHREC2011 dataset in to 30 categories ('ant', 'pliers', 'laptop', etc). The dataset contains 20 meshes from each category, for a total of 600 inputs. The variants of each mesh are nonrigid deformed versions of one another, which makes intrinsic surface-based methods highly effective.

As with past work, we use this dataset to test the effectiveness of our model with very small amounts of training data, and train on just 10 inputs per class, selected via random split. FanNet gets nearly perfect accuracy, without any data augmentation when HKS (Heat Kernel Signature) features are used as input.

The original dataset contained meshes of about 10,000 vertices, with imperfect mesh quality (some degenerate faces, etc). In the MeshCNN paper, these were simplified to high-quality meshes of <1000 vertices, which have been widely used in subsequent work. FanNet is tested on both variants of the dataset, with similar results on each but a small improvement on the original high-resolution data. This repositiory has code and instructions for running on either dataset.

### Prerequisites

FanNet depends on pytorch, as well as a handful of other fairly typical numerical packages. These can usually be installed manually without much trouble, but alternately a conda environment file is also provided (see conda documentation for additional instructions). These package versions were tested with CUDA 11.7 on a Linux machine with Ubuntu 20.04.4 LTS. 

 ```sh
  conda env create --name fannet -f environment.yml
  ```
The code assumes a GPU with CUDA support. FanNet has minimal memory requirements; 8 GB GPU memory should be sufficient.

### Data

  The **original SHREC11 models** can be downloaded here: https://drive.google.com/uc?export=download&id=1O_P03aAxhjCOKQH2n71j013-EfSmEp5e. The relevant files are inside that archive, in the `SHREC11_test_database_new.zip` file, which is password protected with the password `SHREC11@NIST`. We also include the `data/original/categories.txt` file in this repositiory, giving ground truth labels.

  ```sh
  unzip SHREC2011_NonRigid.zip 
  unzip -P SHREC11@NIST NonRigid/SHREC11_test_database_new.zip -d data/original/raw
  ```

  The **simplified models** from MeshCNN can be downloaded here (link from the MeshCNN authors): https://www.dropbox.com/s/w16st84r6wc57u7/shrec_16.tar.gz. Despite the filename, this really is the shapes from the SHREC 2011 dataset. Extract it to the `data/simplified/raw/` directory.

  ```sh
  tar -xf shrec_16.tar.gz -C data/simplified/raw
  ```

### Training from scratch

After getting ready the data for original and simplified meshes, please go to the folder `experiments/classification_shrec11` and use the following to activate fannet environment:

```sh
conda activate fannet
```
Now we can start the training process. In order to replicate the results residing in the last two rows of Table 6 of the manuscript named "FanNet: A Mesh Convolution Operator for Learning Dense Maps", use the python commands below for original and simplified meshes respectively. As you can see input_features type should be hks and the spoke_length parameters should be set to given values in the commands.

On each training run, we generate a random train/test split with 10 training inputs per-class.

To train the models on the **original** SHREC meshes, use

```python
python classification_shrec11.py --dataset_type=original --input_features=hks --spoke_length=0.0,0.02,0.04
```

And likewise, to train on the simplified meshes

```python
python classification_shrec11.py --dataset_type=simplified --input_features=hks --spoke_length=0.0,0.1,0.2
```

There will be variance in the final accuracy, because the networks generally predict just 0-3 test models incorrectly, and the test split is randomized. Perform multiple runs to get a good sample!

**Note:** This experiment is configured to generate a random test/train split on each run. For this reason, no evaluation mode or pretrained models are included to avoid potential mistakes of testing on a set which overlaps with the train set which was used for the model.

## Correspondence Task
Will be available soon!

---

## Updates for DefFanNet

To successfully run the experiments on a Windows machine using WSL, several critical steps were required, including the installation of missing system-level libraries, numerous missing Python dependencies.


### Initial Environment Setup (WSL & CUDA)

Before setting up the project, you must prepare your WSL environment for GPU-accelerated computing.

- **Install WSL** (Windows Subsystem for Linux): Open PowerShell as an Administrator and run wsl --install to install WSL and the default Ubuntu distribution.

- **Install NVIDIA Drivers on Windows**: Ensure the latest NVIDIA drivers are installed on your host Windows machine to enable GPU access from within WSL.

- **Install CUDA Toolkit inside WSL**: Install the CUDA 11.7 toolkit inside your Ubuntu environment to allow PyTorch to utilize the GPU.

### Conda Environment and Python Dependency Installation

The following steps will create the Conda environment and install all required dependencies. 

#### Create the Base Conda Environment

Navigate to the project's root directory and create the Conda environment from the provided file.

```
conda env create -f environment.yml -n fannet
conda activate fannet
```
####  Install Missing Python Packages
The following packages were required by the code and must be installed manually in WSL configuration.

**1. Scikit-learn**:

Install via Conda.

Bash
```
conda install scikit-learn 
```

**2. Potpourri3d**:

The Conda installation failed due to a dependency conflict (LibMambaUnsatisfiableError). The issue can be resolved by using pip instead.

Bash
```
pip install potpourri3d
```
**3. OpenMesh**:

Install via the conda-forge channel.

Bash
```
conda install -c conda-forge openmesh
```

####  Compile and Install robust-laplacian from Source

This library must be compiled manually.

**1. Install System-Level Build Tools**:

Bash
```
sudo apt-get update
sudo apt-get install build-essential cmake libsuitesparse-dev libblas-dev liblapack-dev
```
**2. Upgrade CMake**: The version of CMake on the system is too old. Install a newer version into the Conda environment using pip.

Bash
```
pip install --upgrade cmake
```
**3. Clone the Repository and its Submodules**:

Bash
```
git clone https://github.com/nmwsharp/robust-laplacians-py.git
cd robust-laplacians-py
git submodule update --init --recursive
```
**4. Compile and Install**: The build script is incompatible with the new CMake version. Use the --config-settings flag to pass a compatibility flag.

Bash
```
pip install . --config-settings=cmake.args="-DCMAKE_POLICY_VERSION_MINIMUM=3.5"
```

####  Resolving Runtime Errors

After installation, a critical runtime error related to NumPy versioning must be fixed.


Downgrade NumPy to a compatible version.

Bash
```
pip install "numpy<2"
```

###  Data Setup

1. Download the simplified models (shrec_16.tar.gz) from the link in the original README. Place the archive in the root of the FanNet project directory.

2. Create the target directory and extract the archive into it.

```
# Navigate to the project's root directory
cd /path/to/FanNet/

# Create the directory structure the script expects
mkdir -p experiments/classification_shrec11/data/simplified/raw/

# Extract the data into the correct location
tar -xf shrec_16.tar.gz -C experiments/classification_shrec11/data/simplified/raw/
```

###  Running the Experiment


#### 1. from the Terminal

```
# Activate the environment
conda activate fannet

# Navigate to the experiment directory
cd experiments/classification_shrec11

# Run the training script
python classification_shrec11.py --dataset_type=simplified --input_features=hks --spoke_length=0.0,0.1,0.2
```


#### 2. VS Code Integration

**1. Install the Python Extension in WSL**

Open the Extensions view and ensure the official Microsoft Python extension is installed for your WSL: Ubuntu environment.

**2. Select the Interpreter**

Open the Command Palette (Ctrl+Shift+P) and use Python: Select Interpreter to choose the fannet Conda environment.

**3. Create a Launch Configuration**

Go to the "Run and Debug" view.

Click "create a launch.json file" and select "Python File".

Replace the generated launch.json file with the one in repo.

**4. Run**

You can now start the experiment by pressing F5 or clicking the green "play" button in the "Run and Debug" panel.