# Shopping

## Predicting Whether Online Shoppers Will Complete a Purchase

When users shop online, not all of them end up completing a purchase. In fact, most visitors to an online shopping website leave without buying anything. Being able to predict whether a user intends to make a purchase can be extremely valuable—for example, a website might display a discount or promotional offer if it predicts that a user is unlikely to complete a purchase.

This project applies **machine learning** techniques to predict whether an online shopping session will result in a purchase, based on user behavior and session data.

---

## Requirements

To run this project, ensure you have the following:

- **Python 3.12.2** or higher
  Download Python: [https://www.python.org/downloads/](https://www.python.org/downloads/)

---

## Getting Started

Follow these steps to set up and run the project:

1. **Clone the repository** and navigate to the project directory:

   ```bash
   git clone https://github.com/laouali80/shopping_prediction_AI_CS.git
   cd shopping_prediction_AI_CS
   ```

2. **Install Virtual Environment** (optional):
   - For Windows:

     ```bash
     pip install virtualenv
     ```

   - For Linux/Mac:

     ```bash
     pip3 install virtualenv
     ```

3. **Create a Virtual Environment** (optional):
   - For Windows:

     ```bash
     python -m venv venv
     ```

   - For Linux/Mac:

     ```bash
     python3 -m venv venv
     ```

4. **Activate the Virtual Environment** (optional):
   - For Windows:

     ```bash
     venv\Scripts\activate
     ```

   - For Linux/Mac:

     ```bash
     source venv/bin/activate
     ```

5. **Install Dependencies** (optional):

   ```bash
   pip install -r requirements.txt
   ```

---

## Project Structure

- **`shopping.csv`**
  The dataset containing information about approximately **12,000 online shopping sessions**, with one row per session. Features include:
  - Page visit counts and durations (Administrative, Informational, ProductRelated)
  - Google Analytics metrics (BounceRates, ExitRates, PageValues)
  - Session context (SpecialDay, Month, Weekend)
  - User attributes (OperatingSystems, Browser, Region, TrafficType, VisitorType)

  The final column, **`Revenue`**, is the target label:
  - `TRUE` if the user made a purchase
  - `FALSE` otherwise

- **`shopping.py`**
  The main script that:
  - Loads and preprocesses the data
  - Splits the dataset into training and testing sets
  - Trains a machine learning model
  - Makes predictions on the test set
  - Evaluates performance using **sensitivity (true positive rate)** and **specificity (true negative rate)**

---

## Example Output

### Command

```bash
python shopping.py shopping.csv
```

### Sample Result

```
Correct: 4088
Incorrect: 844
True Positive Rate: 41.02%
True Negative Rate: 90.55%
```

---

## Contributing

Contributions are welcome! If you would like to contribute:

1. Fork the repository.
2. Create a new branch for your feature or bugfix.
3. Commit your changes and push them to the branch.
4. Submit a pull request.

---

## Acknowledgments

- Inspired by the **CS50 AI** course.

---

Enjoy exploring how machine learning can predict user behavior in online shopping environments! 🛒🤖
