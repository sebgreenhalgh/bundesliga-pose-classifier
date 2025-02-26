# Bundesliga_AI_hackathon
Challenge 1 of the Bundesliga AI Hackathon, about player pose classification.

# Classification of players' poses

## Table of Contents

- [Project Overview](#project-overview)
- [Repository Structure](#repository-structure)
- [Setup and Installation](#setup-and-installation)
- [Usage](#usage)
- [Team](#team)
- [Contributing](#contributing)
- [License](#license)

## Project Overview

The objective of this project is to develop an automated system that processes and classifies photographs of football players. The system will identify various poses and gestures and label each image accordingly.

## Repository Structure
```
Bundesliga_AI_hackathon/
│
├── notebooks/                # SageMaker Notebook(s)
│   └── main.ipynb            # Main notebook with narrative, experiments, and visualization
│
├── src/                      # Core modules:
│   ├── __init__.py
│   ├── data_loader.py        # Functions for loading & preprocessing images
│   ├── model.py              # Model architecture
│   ├── trainer.py            # Training loops, loss functions, optimizers, callbacks
│   ├── evaluator.py          # Functions for evaluating model performance
│   └── utils.py              # Utility functions
│
├── requirements.txt          # List of required libraries
│
├── docs/                     # Documentation (setup instructions, PRFAQ, team notes)
│   └── README.md
│
└── scripts/                  # Helper scripts for deployment
    └── deploy.py
```
## Setup and Installation

Follow these steps to set up the project on your laptop or PC:

1. **Clone the repository**

   Open your terminal (Command Prompt/PowerShell on Windows, Terminal on macOS or Linux) and run:

   ```bash
   git clone https://github.com/yourusername/Bundesliga_AI_hackathon.git
   cd Bundesliga_AI_hackathon
   ```

2. **Create a Virtual Environment**

   For Windows:
   
   ```bash
   python -m venv bai_env
   bai_env\Scripts\activate
   ```
   
   For macOS and Linux:

   ```bash
   python3 -m venv bai_env
   source bai_env/bin/activate
   ```

3. **Install Dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Environment Variables**

   IGNORE FOR NOW

   DATA_DIR = ./data

5. **Run the Project**

   For Notebooks:

   Open the notebooks/main.ipynb file in Jupyter Notebook or AWS SageMaker.

   - Launch Jupyter Notebook on macOS and Linux by running:

     ```bash
     jupyter notebook
     ```

   - Launch Jupyter Notebook on Windows via Command Prompt, PowerShell, or Anaconda Prompt.
  
   For Python Scripts:

   Run individual scripts from the command line. For example, if I want to train the model.

   ```bash
   python src/trainer.py
   ```

6. **Troubleshooting**

   Ensure all dependencies are installed by checking the output of pip install -r requirements.txt

   Confirm your virtual environment is activated.

   Review any error messages for missing packages or configuration issues.

   Make sure to let me know if there are any further issues.

## Usage

After setting up the environment and installing dependencies, you can now run the project:

1. Activate the virtual environment
2. Launch Jupyter Notebook
3. Open main.ipynb
4. Run the Python Scripts:

   - **Training**
  
     ```bash
     python src/trainer.py
     ```

   - **Evaluating**
  
     ```bash
     python src/evaluator.py
     ```

   - **Data Preparation**
  
     ```bash
     python src/data_loader.py
     ```

   - **Utilities**
  
     The src/utils.py module contains helper functions for tasks like plotting and saving outputs, which can be imported and used in our custom scripts.

For any issues or further instructions, please refer to the **Troubleshooting** section in this README or contact me.

## Team

Our project is a collaborative effort by a team of five BAI students from Bocconi University. Below is a summary of our team members and their key responsibilities:

| **Team Member** | **Role** |
|-----------------|----------------------|
| **Hugo Arsénio** | Lead for Model Training. |
| **Sebastian Greenhalgh** | Support for Model Training and Data Preparation. |
| **Ramiro Pascual**   | Lead for Model Architecture. |
| **Lev Svetlichnyi**   | Support for Model Architecture. |
| **Dan Anghel**| Lead for Data Preparation. |

## Contributing

1. **Fork the Repository:**

   Click the "Fork" button at the top right of the repository page to create your own copy of the project.

2. **Create a New Branch:**

   Create a new branch for your feature or bug fix using a descriptive name. For example:

   ```bash
   git checkout -b feature/short-description
   ```

3. **Make your changes:**

   Implement your improvements or fixes, and please make sure your code adheres to the project's style and quality standards. **Run tests to verify your changes.**

4. **Commit your changes:**

   ```bash
   git add .
   git commit -m "Add new feature for [brief description]"
   ```

5. **Push your Branch:**

   Push your branch to your forked repository:

   ```bash
   git push origin feature/short-description
   ```

6. **Open a Pull Request:**

   Create a pull request (PR) from your branch to the main branch of the Bundesliga_AI_hackathon repository. In your PR description, include:

   - A brief summary of your changes.
   - Any relevant issue numbers.
   - Additional context or testing instructions.

**Code Review**

All contributions will be reviewed by at least one team member and discussed with all team members. 

**Reporting Issues**

If you find any bugs or have suggestions for improvements, please open an issue with detailed information, including steps to reproduce the problem when applicable.

**Additional Guidelines**

- Code Style: Follow the established coding conventions.
- Testing: Ensure that new features or bug fixes include appropriate tests.
- Documentation: Update the documentation as needed to reflect your changes.

**Thank you for contributing to the Bundesliga_AI_hackathon project!**

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
