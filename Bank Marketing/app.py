from flask import Flask, request, render_template_string
import pickle
import pandas as pd


# ============================================================
# DATASET VARIABLES - BANK MARKETING DATASET
# ============================================================
#
# # bank client data:
#    1 - age (numeric)
#    2 - job : type of job (categorical: "admin.","unknown","unemployed",
#              "management","housemaid","entrepreneur","student",
#              "blue-collar","self-employed","retired","technician","services")
#    3 - marital : marital status (categorical: "married","divorced","single";
#              note: "divorced" means divorced or widowed)
#    4 - education (categorical: "unknown","secondary","primary","tertiary")
#    5 - default: has credit in default? (binary: "yes","no")
#    6 - balance: average yearly balance, in euros (numeric)
#    7 - housing: has housing loan? (binary: "yes","no")
#    8 - loan: has personal loan? (binary: "yes","no")
#
# # related with the last contact of the current campaign:
#    9 - contact: contact communication type (categorical: "unknown","telephone","cellular")
#    10 - day: last contact day of the month (numeric)
#    11 - month: last contact month of year (categorical: "jan", "feb", "mar", ..., "nov", "dec")
#    12 - duration: last contact duration, in seconds (numeric)
#
# # other attributes:
#    13 - campaign: number of contacts performed during this campaign and for
#              this client (numeric, includes last contact)
#    14 - pdays: number of days that passed by after the client was last
#              contacted from a previous campaign (numeric, -1 means client
#              was not previously contacted)
#    15 - previous: number of contacts performed before this campaign and for
#              this client (numeric)
#    16 - poutcome: outcome of the previous marketing campaign
#              (categorical: "unknown","other","failure","success")
#
# NOTE: "poutcome" is documented here for completeness but is NOT used as an
# input feature in this application, since it was not included among the
# features used to train the loaded model.
#
# ============================================================


# ============================================================
# FLASK APPLICATION
# ============================================================

app = Flask(__name__)


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

model = pickle.load(open('model.pkl', 'rb'))


# ============================================================
# HTML + CSS
# ============================================================

HTML = """

<!DOCTYPE html>

<html lang="en">

<head>

    <meta charset="UTF-8">

    <meta name="viewport"
          content="width=device-width, initial-scale=1.0">

    <title>Bank Marketing Prediction</title>


    <style>

        /* ==================================================
           GENERAL
           ================================================== */

        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }


        body {

            font-family: Arial, Helvetica, sans-serif;

            background:
                linear-gradient(
                    135deg,
                    #eef2ff,
                    #f8fafc
                );

            min-height: 100vh;

            display: flex;

            justify-content: center;

            align-items: center;

            padding: 30px;

            color: #333;
        }


        /* ==================================================
           CONTAINER
           ================================================== */

        .container {

            width: 100%;

            max-width: 950px;

            background: white;

            padding: 40px;

            border-radius: 18px;

            box-shadow:
                0 15px 40px
                rgba(0, 0, 0, 0.10);
        }


        /* ==================================================
           TITLE
           ================================================== */

        h1 {

            text-align: center;

            color: #1e293b;

            margin-bottom: 10px;

            font-size: 32px;
        }


        .subtitle {

            text-align: center;

            color: #64748b;

            margin-bottom: 35px;

            font-size: 15px;
        }


        /* ==================================================
           INSTRUCTIONS
           ================================================== */

        .instructions {

            background: #f8fafc;

            border: 1px solid #e2e8f0;

            border-radius: 12px;

            padding: 25px;

            margin-bottom: 35px
        }


        .instructions h2 {

            color: #1e293b;

            font-size: 22px;

            margin-bottom: 15px;
        }


        .instructions p {

            color: #475569;

            font-size: 14px;

            line-height: 1.6;

            margin-bottom: 15px;
        }


        .instructions-grid {

            display: grid;

            grid-template-columns:
                repeat(2, 1fr);

            gap: 12px 25px;
        }


        .instruction-item {

            background: white;

            border: 1px solid #e2e8f0;

            border-radius: 8px;

            padding: 12px;

            font-size: 13px;

            line-height: 1.5;

            color: #475569;
        }


        .instruction-item strong {

            color: #1e293b;
        }


        .note {

            margin-top: 18px;

            padding: 12px;

            background: #eef2ff;

            border-left: 4px solid #4f46e5;

            border-radius: 5px;

            color: #334155;

            font-size: 13px;

            line-height: 1.5;
        }


        /* ==================================================
           FORM
           ================================================== */

        form {

            display: grid;

            grid-template-columns:
                repeat(2, 1fr);

            gap: 20px;
        }


        .form-group {

            display: flex;

            flex-direction: column;
        }


        label {

            font-weight: bold;

            margin-bottom: 7px;

            color: #334155;

            font-size: 14px;
        }


        input,
        select {

            width: 100%;

            padding: 12px;

            border: 1px solid #cbd5e1;

            border-radius: 8px;

            font-size: 15px;

            background-color: #fff;

            transition: 0.2s;
        }


        input:focus,
        select:focus {

            outline: none;

            border-color: #4f46e5;

            box-shadow:
                0 0 0 3px
                rgba(79, 70, 229, 0.12);
        }


        /* ==================================================
           BUTTON
           ================================================== */

        button {

            grid-column: 1 / -1;

            margin-top: 15px;

            padding: 14px;

            border: none;

            border-radius: 9px;

            background: #4f46e5;

            color: white;

            font-size: 17px;

            font-weight: bold;

            cursor: pointer;

            transition: 0.2s;
        }


        button:hover {

            background: #3730a3;

            transform:
                translateY(-2px);

            box-shadow:
                0 5px 15px
                rgba(79, 70, 229, 0.25);
        }


        /* ==================================================
           RESULT
           ================================================== */

        .result-container {

            text-align: center;
        }


        .result-title {

            font-size: 30px;

            margin-bottom: 20px;

            color: #1e293b;
        }


        .result {

            font-size: 28px;

            font-weight: bold;

            padding: 20px;

            border-radius: 12px;

            margin-bottom: 25px;
        }


        .success {

            background: #dcfce7;

            color: #166534;
        }


        .rejected {

            background: #fee2e2;

            color: #991b1b;
        }


        .back-button {

            display: inline-block;

            text-decoration: none;

            padding: 12px 25px;

            background: #4f46e5;

            color: white;

            border-radius: 8px;

            font-weight: bold;

            transition: 0.2s;
        }


        .back-button:hover {

            background: #3730a3;
        }


        /* ==================================================
           RESPONSIVE
           ================================================== */

        @media (max-width: 700px) {

            body {

                padding: 15px;
            }


            .container {

                padding: 25px;
            }


            form {

                grid-template-columns: 1fr;
            }


            .instructions-grid {

                grid-template-columns: 1fr;
            }


            h1 {

                font-size: 25px;
            }
        }

    </style>

</head>


<body>


<div class="container">

    <h1>
        Bank Marketing Prediction
    </h1>


    <p class="subtitle">

        Predict whether a client will subscribe
        to a term deposit.

    </p>


    <!-- ==================================================
         INSTRUCTIONS
         ================================================== -->

    <div class="instructions">

        <h2>
            Instructions
        </h2>

        <p>
            Enter the client's information according to
            the descriptions below. Numerical variables
            must follow the indicated limits, while
            categorical variables must be selected from
            the available options.
        </p>


        <div class="instructions-grid">


            <div class="instruction-item">

                <strong>1. Age</strong><br>

                Client's age in years.<br>

                <strong>Allowed:</strong>
                18 to 100.
            </div>


            <div class="instruction-item">

                <strong>2. Job</strong><br>

                Type of job.<br>

                <strong>Options:</strong>
                admin., unknown, unemployed, management,
                housemaid, entrepreneur, student,
                blue-collar, self-employed, retired,
                technician, services.
            </div>


            <div class="instruction-item">

                <strong>3. Marital</strong><br>

                Marital status.<br>

                <strong>Options:</strong>
                married, divorced/widowed, single.
            </div>


            <div class="instruction-item">

                <strong>4. Education</strong><br>

                Education level.<br>

                <strong>Options:</strong>
                unknown, secondary, primary, tertiary.
            </div>


            <div class="instruction-item">

                <strong>5. Default</strong><br>

                Whether the client has credit in default.<br>

                <strong>Options:</strong>
                yes or no.
            </div>


            <div class="instruction-item">

                <strong>6. Balance</strong><br>

                Average yearly balance in euros.<br>

                <strong>Allowed:</strong>
                Numeric value. Negative values are possible.
            </div>


            <div class="instruction-item">

                <strong>7. Housing</strong><br>

                Whether the client has a housing loan.<br>

                <strong>Options:</strong>
                yes or no.
            </div>


            <div class="instruction-item">

                <strong>8. Personal Loan</strong><br>

                Whether the client has a personal loan.<br>

                <strong>Options:</strong>
                yes or no.
            </div>


            <div class="instruction-item">

                <strong>9. Contact</strong><br>

                Type of communication used for contact.<br>

                <strong>Options:</strong>
                unknown, telephone, cellular.
            </div>


            <div class="instruction-item">

                <strong>10. Day</strong><br>

                Day of the month when the client was last contacted.<br>

                <strong>Allowed:</strong>
                1 to 31.
            </div>


            <div class="instruction-item">

                <strong>11. Month</strong><br>

                Month when the client was last contacted.<br>

                <strong>Options:</strong>
                jan, feb, mar, apr, may, jun,
                jul, aug, sep, oct, nov, dec.
            </div>


            <div class="instruction-item">

                <strong>12. Duration</strong><br>

                Duration of the last contact in seconds.<br>

                <strong>Allowed:</strong>
                0 or greater.
            </div>


            <div class="instruction-item">

                <strong>13. Campaign</strong><br>

                Number of contacts performed during
                the current campaign, including the last contact.<br>

                <strong>Allowed:</strong>
                1 or greater.
            </div>


            <div class="instruction-item">

                <strong>14. Pdays</strong><br>

                Number of days since the client was last
                contacted in a previous campaign.<br>

                <strong>Allowed:</strong>
                -1 or greater.<br>

                <strong>-1 means:</strong>
                client was not previously contacted.
            </div>


            <div class="instruction-item">

                <strong>15. Previous</strong><br>

                Number of contacts performed before
                the current campaign.<br>

                <strong>Allowed:</strong>
                0 or greater.
            </div>


            <div class="instruction-item">

                <strong>16. Poutcome</strong><br>

                Outcome of the previous marketing campaign.<br>

                <strong>Options:</strong>
                unknown, other, failure, success.<br>

                <strong>Note:</strong>
                This variable is not currently used
                as an input in this application because
                it was not included in the model features.
            </div>


        </div>


        <div class="note">

            <strong>Important:</strong>
            The model was trained using one-hot encoding
            for categorical variables. The application
            automatically converts the selected categories
            into the same format expected by the trained model.

        </div>

    </div>


    <!-- ==================================================
         FORM
         ================================================== -->

    <form action="/predict" method="POST">


        <!-- ================================
             NUMERICAL FEATURES
             ================================= -->


        <div class="form-group">

            <label>
                Age
            </label>

            <input
                type="number"
                name="age"
                min="18"
                max="100"
                step="1"
                placeholder="18 - 100"
                required
            >

        </div>


        <div class="form-group">

            <label>
                Balance (€)
            </label>

            <input
                type="number"
                name="balance"
                step="any"
                placeholder="Example: 1500"
                required
            >

        </div>


        <div class="form-group">

            <label>
                Day of Contact
            </label>

            <input
                type="number"
                name="day"
                min="1"
                max="31"
                step="1"
                placeholder="1 - 31"
                required
            >

        </div>


        <div class="form-group">

            <label>
                Call Duration (seconds)
            </label>

            <input
                type="number"
                name="duration"
                min="0"
                step="1"
                placeholder="Example: 180"
                required
            >

        </div>


        <div class="form-group">

            <label>
                Campaign Contacts
            </label>

            <input
                type="number"
                name="campaign"
                min="1"
                step="1"
                placeholder="1 or greater"
                required
            >

        </div>


        <div class="form-group">

            <label>
                Days Since Previous Contact
            </label>

            <input
                type="number"
                name="pdays"
                min="-1"
                step="1"
                placeholder="-1 = never contacted"
                required
            >

        </div>


        <div class="form-group">

            <label>
                Previous Contacts
            </label>

            <input
                type="number"
                name="previous"
                min="0"
                step="1"
                placeholder="0 or greater"
                required
            >

        </div>


        <!-- ================================
             CATEGORICAL FEATURES
             ================================= -->


        <div class="form-group">

            <label>
                Job
            </label>

            <select name="job" required>

                <option value="admin.">
                    Admin
                </option>

                <option value="blue-collar">
                    Blue Collar
                </option>

                <option value="entrepreneur">
                    Entrepreneur
                </option>

                <option value="housemaid">
                    Housemaid
                </option>

                <option value="management">
                    Management
                </option>

                <option value="retired">
                    Retired
                </option>

                <option value="self-employed">
                    Self Employed
                </option>

                <option value="services">
                    Services
                </option>

                <option value="student">
                    Student
                </option>

                <option value="technician">
                    Technician
                </option>

                <option value="unemployed">
                    Unemployed
                </option>

                <option value="unknown">
                    Unknown
                </option>

            </select>

        </div>


        <div class="form-group">

            <label>
                Marital Status
            </label>

            <select name="marital" required>

                <option value="married">
                    Married
                </option>

                <option value="divorced">
                    Divorced / Widowed
                </option>

                <option value="single">
                    Single
                </option>

            </select>

        </div>


        <div class="form-group">

            <label>
                Education
            </label>

            <select name="education" required>

                <option value="primary">
                    Primary
                </option>

                <option value="secondary">
                    Secondary
                </option>

                <option value="tertiary">
                    Tertiary
                </option>

                <option value="unknown">
                    Unknown
                </option>

            </select>

        </div>


        <div class="form-group">

            <label>
                Credit Default
            </label>

            <select name="default" required>

                <option value="no">
                    No
                </option>

                <option value="yes">
                    Yes
                </option>

            </select>

        </div>


        <div class="form-group">

            <label>
                Housing Loan
            </label>

            <select name="housing" required>

                <option value="no">
                    No
                </option>

                <option value="yes">
                    Yes
                </option>

            </select>

        </div>


        <div class="form-group">

            <label>
                Personal Loan
            </label>

            <select name="loan" required>

                <option value="no">
                    No
                </option>

                <option value="yes">
                    Yes
                </option>

            </select>

        </div>


        <div class="form-group">

            <label>
                Contact Type
            </label>

            <select name="contact" required>

                <option value="cellular">
                    Cellular
                </option>

                <option value="telephone">
                    Telephone
                </option>

                <option value="unknown">
                    Unknown
                </option>

            </select>

        </div>


        <div class="form-group">

            <label>
                Month
            </label>

            <select name="month" required>

                <option value="jan">
                    January
                </option>

                <option value="feb">
                    February
                </option>

                <option value="mar">
                    March
                </option>

                <option value="apr">
                    April
                </option>

                <option value="may">
                    May
                </option>

                <option value="jun">
                    June
                </option>

                <option value="jul">
                    July
                </option>

                <option value="aug">
                    August
                </option>

                <option value="sep">
                    September
                </option>

                <option value="oct">
                    October
                </option>

                <option value="nov">
                    November
                </option>

                <option value="dec">
                    December
                </option>

            </select>

        </div>


        <!-- ================================
             BUTTON
             ================================= -->


        <button type="submit">

            Predict

        </button>


    </form>

</div>


</body>

</html>

"""


# ============================================================
# HOME
# ============================================================

@app.route('/')
def home():

    return render_template_string(HTML)


# ============================================================
# PREDICTION
# ============================================================

@app.route('/predict', methods=['POST'])
def predict():

    # ------------------------------------------
    # Get numerical values
    # ------------------------------------------

    age = float(request.form['age'])

    balance = float(request.form['balance'])

    day = float(request.form['day'])

    duration = float(request.form['duration'])

    campaign = float(request.form['campaign'])

    pdays = float(request.form['pdays'])

    previous = float(request.form['previous'])


    # ------------------------------------------
    # Get categorical values
    # ------------------------------------------

    job = request.form['job']

    marital = request.form['marital']

    education = request.form['education']

    default = request.form['default']

    housing = request.form['housing']

    loan = request.form['loan']

    contact = request.form['contact']

    month = request.form['month']


    # ========================================================
    # CREATE FEATURES
    # ========================================================

    features = {

        # Numerical
        'age': age,
        'balance': balance,
        'day': day,
        'duration': duration,
        'campaign': campaign,
        'pdays': pdays,
        'previous': previous,


        # Job
        'job_blue-collar': 0,
        'job_entrepreneur': 0,
        'job_housemaid': 0,
        'job_management': 0,
        'job_retired': 0,
        'job_self-employed': 0,
        'job_services': 0,
        'job_student': 0,
        'job_technician': 0,
        'job_unemployed': 0,
        'job_unknown': 0,


        # Marital
        'marital_married': 0,
        'marital_single': 0,


        # Education
        'education_secondary': 0,
        'education_tertiary': 0,
        'education_unknown': 0,


        # Default
        'default_yes': 0,


        # Housing
        'housing_yes': 0,


        # Loan
        'loan_yes': 0,


        # Contact
        'contact_telephone': 0,
        'contact_unknown': 0,


        # Month
        'month_aug': 0,
        'month_dec': 0,
        'month_feb': 0,
        'month_jan': 0,
        'month_jul': 0,
        'month_jun': 0,
        'month_mar': 0,
        'month_may': 0,
        'month_nov': 0,
        'month_oct': 0,
        'month_sep': 0

    }


    # ========================================================
    # ONE-HOT ENCODING
    # ========================================================


    # ------------------------------------------
    # Job
    # ------------------------------------------

    if job != 'admin.':

        features['job_' + job] = 1


    # ------------------------------------------
    # Marital
    # ------------------------------------------

    if marital == 'married':

        features['marital_married'] = 1

    elif marital == 'single':

        features['marital_single'] = 1


    # divorced is the reference category


    # ------------------------------------------
    # Education
    # ------------------------------------------

    if education == 'secondary':

        features['education_secondary'] = 1

    elif education == 'tertiary':

        features['education_tertiary'] = 1

    elif education == 'unknown':

        features['education_unknown'] = 1


    # primary is the reference category


    # ------------------------------------------
    # Default
    # ------------------------------------------

    if default == 'yes':

        features['default_yes'] = 1


    # ------------------------------------------
    # Housing
    # ------------------------------------------

    if housing == 'yes':

        features['housing_yes'] = 1


    # ------------------------------------------
    # Loan
    # ------------------------------------------

    if loan == 'yes':

        features['loan_yes'] = 1


    # ------------------------------------------
    # Contact
    # ------------------------------------------

    if contact == 'telephone':

        features['contact_telephone'] = 1

    elif contact == 'unknown':

        features['contact_unknown'] = 1


    # cellular is the reference category


    # ------------------------------------------
    # Month
    # ------------------------------------------

    if month != 'apr':

        features['month_' + month] = 1


    # apr is the reference category


    # ========================================================
    # CREATE DATAFRAME
    # ========================================================

    feature_values = pd.DataFrame([features])


    # ========================================================
    # COLUMN ORDER
    # ========================================================

    feature_columns = [

        'age',
        'balance',
        'day',
        'duration',
        'campaign',
        'pdays',
        'previous',

        'job_blue-collar',
        'job_entrepreneur',
        'job_housemaid',
        'job_management',
        'job_retired',
        'job_self-employed',
        'job_services',
        'job_student',
        'job_technician',
        'job_unemployed',
        'job_unknown',

        'marital_married',
        'marital_single',

        'education_secondary',
        'education_tertiary',
        'education_unknown',

        'default_yes',

        'housing_yes',

        'loan_yes',

        'contact_telephone',
        'contact_unknown',

        'month_aug',
        'month_dec',
        'month_feb',
        'month_jan',
        'month_jul',
        'month_jun',
        'month_mar',
        'month_may',
        'month_nov',
        'month_oct',
        'month_sep'

    ]


    # Make sure columns have the correct order

    feature_values = feature_values[feature_columns]


    # ========================================================
    # PREDICTION
    # ========================================================

    prediction = model.predict(feature_values)[0]


    # ========================================================
    # RESULT PAGE
    # ========================================================

    if prediction == 1:

        result = "Subscribed"

        result_class = "success"

        message = (
            "The model predicts that this client "
            "will subscribe to a term deposit."
        )

    else:

        result = "Not Subscribed"

        result_class = "rejected"

        message = (
            "The model predicts that this client "
            "will not subscribe to a term deposit."
        )


    # ========================================================
    # RESULT HTML
    # ========================================================

    RESULT_HTML = f"""

    <!DOCTYPE html>

    <html lang="en">

    <head>

        <meta charset="UTF-8">

        <meta name="viewport"
              content="width=device-width, initial-scale=1.0">

        <title>Prediction Result</title>


        <style>

            * {{

                margin: 0;

                padding: 0;

                box-sizing: border-box;

            }}


            body {{

                font-family: Arial, Helvetica, sans-serif;

                background:
                    linear-gradient(
                        135deg,
                        #eef2ff,
                        #f8fafc
                    );

                min-height: 100vh;

                display: flex;

                justify-content: center;

                align-items: center;

            }}


            .container {{

                background: white;

                width: 90%;

                max-width: 600px;

                padding: 45px;

                border-radius: 18px;

                text-align: center;

                box-shadow:
                    0 15px 40px
                    rgba(0, 0, 0, 0.10);

            }}


            h1 {{

                color: #1e293b;

                margin-bottom: 25px;

            }}


            .result {{

                font-size: 30px;

                font-weight: bold;

                padding: 25px;

                border-radius: 12px;

                margin-bottom: 20px;

            }}


            .success {{

                background: #dcfce7;

                color: #166534;

            }}


            .rejected {{

                background: #fee2e2;

                color: #991b1b;

            }}


            p {{

                color: #64748b;

                margin-bottom: 30px;

                line-height: 1.5;

            }}


            a {{

                display: inline-block;

                text-decoration: none;

                background: #4f46e5;

                color: white;

                padding: 13px 25px;

                border-radius: 8px;

                font-weight: bold;

            }}


            a:hover {{

                background: #3730a3;

            }}

        </style>

    </head>


    <body>


        <div class="container">

            <h1>
                Prediction Result
            </h1>


            <div class="result {result_class}">

                {result}

            </div>


            <p>

                {message}

            </p>


            <a href="/">

                Make Another Prediction

            </a>

        </div>


    </body>

    </html>

    """


    return render_template_string(RESULT_HTML)


# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == '__main__':

    app.run(debug=True)