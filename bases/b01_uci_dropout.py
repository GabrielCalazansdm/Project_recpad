# 1. Predict Students' Dropout and Academic Success (UCI ID: 697).
# https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success
import pandas as pd
from ucimlrepo import fetch_ucirepo

NAME = "01_uci_higher_ed_dropout"

""" Dataset information
    Source: UCI Machine Learning Repository, ID 697 (CC BY 4.0).
    Instances: 4424 students (one row per student), 36 features + Target, no missing values.
    Students enrolled in undergraduate degrees of a higher education institution in
    Portugal (agronomy, design, education, nursing, journalism, management, social
    service, technologies...). The features are known at enrollment (academic path,
    demographics, socio-economic factors) plus the results of the 1st and 2nd semesters.
    Macroeconomic features (unemployment, inflation, GDP) refer to the enrollment year.
    The authors already handled anomalies, outliers and missing values.

    Citation: M. V. Martins, D. Tolledo, J. Machado, L. M. T. Baptista, V. Realinho (2021).
    "Early prediction of student's performance in higher education: a case study".
    Trends and Applications in Information Systems and Technologies, vol. 1, Advances in
    Intelligent Systems and Computing, Springer. DOI: 10.1007/978-3-030-72657-7_16

Dataset columns
    Marital Status -> 1 – single 2 – married 3 – widower 4 – divorced 5 – facto union 6 – legally separated

    Application mode -> 
        1 - 1st phase - general contingent 
        2 - Ordinance No. 612/93 5 - 1st phase - special contingent (Azores Island) 
        7 - Holders of other higher courses 10 - Ordinance No. 854-B/99 
        15 - International student (bachelor) 
        16 - 1st phase - special contingent (Madeira Island) 
        17 - 2nd phase - general contingent 
        18 - 3rd phase - general contingent 
        26 - Ordinance No. 533-A/99, item b2) (Different Plan) 
        27 - Ordinance No. 533-A/99, item b3 (Other Institution) 
        39 - Over 23 years old 
        42 - Transfer 
        43 - Change of course 
        44 - Technological specialization diploma holders 
        51 - Change of institution/course
        53 - Short cycle diploma holders 
        57 - Change of institution/course (International)
    
    Application order -> 0 - first choice; and 9 last choice
    
    Course -> 
        33 - Biofuel Production Technologies 
        171 - Animation and Multimedia Design 
        8014 - Social Service (evening attendance) 
        9003 - Agronomy 
        9070 - Communication Design 
        9085 - Veterinary Nursing
        9119 - Informatics Engineering
        9130 - Equinculture
        9147 - Management
        9238 - Social Service
        9254 - Tourism
        9500 - Nursing
        9556 - Oral Hygiene
        9670 - Advertising and Marketing Management
        9773 - Journalism and Communication
        9853 - Basic Education
        9991 - Management (evening attendance)
    
    Daytime/evening attendance -> 1 – daytime 0 - evening
    
    Previous qualification ->
        1 - Secondary education
        2 - Higher education - bachelor's degree
        3 - Higher education - degree
        4 - Higher education - master's
        5 - Higher education - doctorate
        6 - Frequency of higher education
        9 - 12th year of schooling - not completed
        10 - 11th year of schooling - not completed
        12 - Other - 11th year of schooling
        14 - 10th year of schooling
        15 - 10th year of schooling - not completed
        19 - Basic education 3rd cycle (9th/10th/11th year) or equiv.
        38 - Basic education 2nd cycle (6th/7th/8th year) or equiv.
        39 - Technological specialization course
        40 - Higher education - degree (1st cycle)
        42 - Professional higher technical course
        43 - Higher education - master (2nd cycle)
        
    Nacionality	->
        1 - Portuguese; 
        2 - German; 
        6 - Spanish; 
        11 - Italian; 
        13 - Dutch; 
        14 - English; 
        17 - Lithuanian; 
        21 - Angolan; 
        22 - Cape Verdean; 
        24 - Guinean; 
        25 - Mozambican; 
        26 - Santomean; 
        32 - Turkish;
        41 - Brazilian; 
        62 - Romanian; 
        100 - Moldova (Republic of); 
        101 - Mexican; 
        103 - Ukrainian; 
        105 - Russian; 
        108 - Cuban;
        109 - Colombian

    Mother's qualification ->
        1 - Secondary Education - 12th Year of Schooling or Eq.
        2 - Higher Education - Bachelor's Degree
        3 - Higher Education - Degree
        4 - Higher Education - Master's
        5 - Higher Education - Doctorate
        6 - Frequency of Higher Education
        9 - 12th Year of Schooling - Not Completed
        10 - 11th Year of Schooling - Not Completed
        11 - 7th Year (Old)
        12 - Other - 11th Year of Schooling
        14 - 10th Year of Schooling
        18 - General commerce course
        19 - Basic Education 3rd Cycle (9th/10th/11th Year) or Equiv.
        22 - Technical-professional course
        26 - 7th year of schooling
        27 - 2nd cycle of the general high school course
        29 - 9th Year of Schooling - Not Completed
        30 - 8th year of schooling
        34 - Unknown
        35 - Can't read or write
        36 - Can read without having a 4th year of schooling
        37 - Basic education 1st cycle (4th/5th year) or equiv.
        38 - Basic Education 2nd Cycle (6th/7th/8th Year) or Equiv.
        39 - Technological specialization course
        40 - Higher education - degree (1st cycle)
        41 - Specialized higher studies course
        42 - Professional higher technical course
        43 - Higher Education - Master (2nd cycle)
        44 - Higher Education - Doctorate (3rd cycle)

    Father's qualification -> same codes as Mother's qualification, plus:
        13 - 2nd year complementary high school course
        20 - Complementary High School Course
        25 - Complementary High School Course - not concluded
        31 - General Course of Administration and Commerce
        33 - Supplementary Accounting and Administration

    Mother's occupation ->
        0 - Student
        1 - Representatives of the Legislative Power and Executive Bodies, Directors,
            Directors and Executive Managers
        2 - Specialists in Intellectual and Scientific Activities
        3 - Intermediate Level Technicians and Professions
        4 - Administrative staff
        5 - Personal Services, Security and Safety Workers and Sellers
        6 - Farmers and Skilled Workers in Agriculture, Fisheries and Forestry
        7 - Skilled Workers in Industry, Construction and Craftsmen
        8 - Installation and Machine Operators and Assembly Workers
        9 - Unskilled Workers
        10 - Armed Forces Professions
        90 - Other Situation
        99 - (blank)
        122 - Health professionals
        123 - Teachers
        125 - Specialists in information and communication technologies (ICT)
        131 - Intermediate level science and engineering technicians and professions
        132 - Technicians and professionals, of intermediate level of health
        134 - Intermediate level technicians from legal, social, sports, cultural and
              similar services
        141 - Office workers, secretaries in general and data processing operators
        143 - Data, accounting, statistical, financial services and registry-related operators
        144 - Other administrative support staff
        151 - Personal service workers
        152 - Sellers
        153 - Personal care workers and the like
        171 - Skilled construction workers and the like, except electricians
        173 - Skilled workers in printing, precision instrument manufacturing, jewelers,
              artisans and the like
        175 - Workers in food processing, woodworking, clothing and other industries and crafts
        191 - Cleaning workers
        192 - Unskilled workers in agriculture, animal production, fisheries and forestry
        193 - Unskilled workers in extractive industry, construction, manufacturing and transport
        194 - Meal preparation assistants

    Father's occupation -> codes 0-10, 90, 99 as in Mother's occupation, plus:
        101 - Armed Forces Officers
        102 - Armed Forces Sergeants
        103 - Other Armed Forces personnel
        112 - Directors of administrative and commercial services
        114 - Hotel, catering, trade and other services directors
        121 - Specialists in the physical sciences, mathematics, engineering and related techniques
        122 - Health professionals
        123 - Teachers
        124 - Specialists in finance, accounting, administrative organization, public and
              commercial relations
        131 - Intermediate level science and engineering technicians and professions
        132 - Technicians and professionals, of intermediate level of health
        134 - Intermediate level technicians from legal, social, sports, cultural and
              similar services
        135 - Information and communication technology technicians
        141 - Office workers, secretaries in general and data processing operators
        143 - Data, accounting, statistical, financial services and registry-related operators
        144 - Other administrative support staff
        151 - Personal service workers
        152 - Sellers
        153 - Personal care workers and the like
        154 - Protection and security services personnel
        161 - Market-oriented farmers and skilled agricultural and animal production workers
        163 - Farmers, livestock keepers, fishermen, hunters and gatherers, subsistence
        171 - Skilled construction workers and the like, except electricians
        172 - Skilled workers in metallurgy, metalworking and similar
        174 - Skilled workers in electricity and electronics
        175 - Workers in food processing, woodworking, clothing and other industries and crafts
        181 - Fixed plant and machine operators
        182 - Assembly workers
        183 - Vehicle drivers and mobile equipment operators
        192 - Unskilled workers in agriculture, animal production, fisheries and forestry
        193 - Unskilled workers in extractive industry, construction, manufacturing and transport
        194 - Meal preparation assistants
        195 - Street vendors (except food) and street service providers

    Previous qualification (grade) -> grade of previous qualification (between 0 and 200)
    Admission grade -> admission grade (between 0 and 200)

    Displaced -> 1 – yes 0 – no
    Educational special needs -> 1 – yes 0 – no
    Debtor -> 1 – yes 0 – no
    Tuition fees up to date -> 1 – yes 0 – no
    Gender -> 1 – male 0 – female
    Scholarship holder -> 1 – yes 0 – no
    Age at enrollment -> age of the student at enrollment (years)
    International -> 1 – yes 0 – no

    Curricular units 1st sem / 2nd sem -> one column per semester for each item:
        (credited) - number of curricular units credited
        (enrolled) - number of curricular units enrolled
        (evaluations) - number of evaluations to curricular units
        (approved) - number of curricular units approved
        (grade) - grade average (between 0 and 20; continuous, although UCI lists it
                  as integer)
        (without evaluations) - number of curricular units without evaluations

    Unemployment rate -> unemployment rate (%)
    Inflation rate -> inflation rate (%)
    GDP -> gross domestic product (GDP)

    Target -> Dropout, Enrolled or Graduate, at the end of the normal duration of the
        course. In preproc: Dropout -> target = 1; Enrolled / Graduate -> target = 0.
"""


def load() -> pd.DataFrame:
    """Downloads the raw dataset and applies preproc."""
    uci = fetch_ucirepo(id=697)
    raw = pd.concat([uci.data.features, uci.data.targets], axis=1)
    return preproc(raw)
    
# Codes shared by the parents' columns (the father's columns use extra codes)
MOTHER_QUALIFICATION_MAPPING = {
    1: "Secondary Education - 12th Year of Schooling or Eq.",
    2: "Higher Education - Bachelor's Degree",
    3: "Higher Education - Degree",
    4: "Higher Education - Master's",
    5: "Higher Education - Doctorate",
    6: "Frequency of Higher Education",
    9: "12th Year of Schooling - Not Completed",
    10: "11th Year of Schooling - Not Completed",
    11: "7th Year (Old)",
    12: "Other - 11th Year of Schooling",
    14: "10th Year of Schooling",
    18: "General commerce course",
    19: "Basic Education 3rd Cycle (9th/10th/11th Year) or Equiv.",
    22: "Technical-professional course",
    26: "7th year of schooling",
    27: "2nd cycle of the general high school course",
    29: "9th Year of Schooling - Not Completed",
    30: "8th year of schooling",
    34: "Unknown",
    35: "Can't read or write",
    36: "Can read without having a 4th year of schooling",
    37: "Basic education 1st cycle (4th/5th year) or equiv.",
    38: "Basic Education 2nd Cycle (6th/7th/8th Year) or Equiv.",
    39: "Technological specialization course",
    40: "Higher education - degree (1st cycle)",
    41: "Specialized higher studies course",
    42: "Professional higher technical course",
    43: "Higher Education - Master (2nd cycle)",
    44: "Higher Education - Doctorate (3rd cycle)",
}

FATHER_QUALIFICATION_MAPPING = {
    **MOTHER_QUALIFICATION_MAPPING,
    13: "2nd year complementary high school course",
    20: "Complementary High School Course",
    25: "Complementary High School Course - not concluded",
    31: "General Course of Administration and Commerce",
    33: "Supplementary Accounting and Administration",
}

OCCUPATION_GROUPS_MAPPING = {
    0: "Student",
    1: "Representatives of the Legislative Power and Executive Bodies, Directors, "
       "Directors and Executive Managers",
    2: "Specialists in Intellectual and Scientific Activities",
    3: "Intermediate Level Technicians and Professions",
    4: "Administrative staff",
    5: "Personal Services, Security and Safety Workers and Sellers",
    6: "Farmers and Skilled Workers in Agriculture, Fisheries and Forestry",
    7: "Skilled Workers in Industry, Construction and Craftsmen",
    8: "Installation and Machine Operators and Assembly Workers",
    9: "Unskilled Workers",
    10: "Armed Forces Professions",
    90: "Other Situation",
    99: "(blank)",
}

MOTHER_OCCUPATION_MAPPING = {
    **OCCUPATION_GROUPS_MAPPING,
    122: "Health professionals",
    123: "Teachers",
    125: "Specialists in information and communication technologies (ICT)",
    131: "Intermediate level science and engineering technicians and professions",
    132: "Technicians and professionals, of intermediate level of health",
    134: "Intermediate level technicians from legal, social, sports, cultural and similar services",
    141: "Office workers, secretaries in general and data processing operators",
    143: "Data, accounting, statistical, financial services and registry-related operators",
    144: "Other administrative support staff",
    151: "Personal service workers",
    152: "Sellers",
    153: "Personal care workers and the like",
    171: "Skilled construction workers and the like, except electricians",
    173: "Skilled workers in printing, precision instrument manufacturing, jewelers, "
         "artisans and the like",
    175: "Workers in food processing, woodworking, clothing and other industries and crafts",
    191: "Cleaning workers",
    192: "Unskilled workers in agriculture, animal production, fisheries and forestry",
    193: "Unskilled workers in extractive industry, construction, manufacturing and transport",
    194: "Meal preparation assistants",
}

FATHER_OCCUPATION_MAPPING = {
    **OCCUPATION_GROUPS_MAPPING,
    101: "Armed Forces Officers",
    102: "Armed Forces Sergeants",
    103: "Other Armed Forces personnel",
    112: "Directors of administrative and commercial services",
    114: "Hotel, catering, trade and other services directors",
    121: "Specialists in the physical sciences, mathematics, engineering and related techniques",
    122: "Health professionals",
    123: "Teachers",
    124: "Specialists in finance, accounting, administrative organization, public and "
         "commercial relations",
    131: "Intermediate level science and engineering technicians and professions",
    132: "Technicians and professionals, of intermediate level of health",
    134: "Intermediate level technicians from legal, social, sports, cultural and similar services",
    135: "Information and communication technology technicians",
    141: "Office workers, secretaries in general and data processing operators",
    143: "Data, accounting, statistical, financial services and registry-related operators",
    144: "Other administrative support staff",
    151: "Personal service workers",
    152: "Sellers",
    153: "Personal care workers and the like",
    154: "Protection and security services personnel",
    161: "Market-oriented farmers and skilled agricultural and animal production workers",
    163: "Farmers, livestock keepers, fishermen, hunters and gatherers, subsistence",
    171: "Skilled construction workers and the like, except electricians",
    172: "Skilled workers in metallurgy, metalworking and similar",
    174: "Skilled workers in electricity and electronics",
    175: "Workers in food processing, woodworking, clothing and other industries and crafts",
    181: "Fixed plant and machine operators",
    182: "Assembly workers",
    183: "Vehicle drivers and mobile equipment operators",
    192: "Unskilled workers in agriculture, animal production, fisheries and forestry",
    193: "Unskilled workers in extractive industry, construction, manufacturing and transport",
    194: "Meal preparation assistants",
    195: "Street vendors (except food) and street service providers",
}

CURRICULAR_ITEMS = ["credited", "enrolled", "evaluations", "approved", "grade",
                    "without evaluations"]


def _one_hot_inline(df: pd.DataFrame, column: str, mapping: dict, prefix: str) -> pd.DataFrame:
    """Maps the numeric codes of `column` to labels and replaces it with one-hot columns.

    Codes missing from `mapping` get 0 in every one-hot column.
    """
    df = df.copy()

    label = f"{prefix}_label"
    df[label] = df[column].map(mapping)
    df_encoded = pd.get_dummies(df, columns=[label], prefix=prefix, dtype=int)
    df = df_encoded.drop(columns=[column])

    return df


def mother_qualification_inline(df : pd.DataFrame) -> pd.DataFrame:
    #one-hot encoder
    return _one_hot_inline(df, "Mother's qualification", MOTHER_QUALIFICATION_MAPPING,
                           "Mother_qual")

def father_qualification_inline(df : pd.DataFrame) -> pd.DataFrame:
    #one-hot encoder
    return _one_hot_inline(df, "Father's qualification", FATHER_QUALIFICATION_MAPPING,
                           "Father_qual")

def mother_occupation_inline(df : pd.DataFrame) -> pd.DataFrame:
    #one-hot encoder
    return _one_hot_inline(df, "Mother's occupation", MOTHER_OCCUPATION_MAPPING,
                           "Mother_occ")

def father_occupation_inline(df : pd.DataFrame) -> pd.DataFrame:
    #one-hot encoder
    return _one_hot_inline(df, "Father's occupation", FATHER_OCCUPATION_MAPPING,
                           "Father_occ")

def previous_qualification_inline(df : pd.DataFrame) -> pd.DataFrame:
    #normalize the values 0-200
    df = df.copy()

    # fixed scale of the grade (0-200): no statistic is computed from the data
    df["Previous qualification (grade)"] = df["Previous qualification (grade)"] / 200.0

    return df

def admission_grade_inline(df : pd.DataFrame) -> pd.DataFrame:
    #normalize the values 0-200
    df = df.copy()

    # fixed scale of the grade (0-200): no statistic is computed from the data
    df["Admission grade"] = df["Admission grade"] / 200.0

    return df

def curricular_units_inline(df : pd.DataFrame) -> pd.DataFrame:
    #sum all semesters and normalize the column, and use the formula (1 -  curricular_units) to return its result
    df = df.copy()

    for item in CURRICULAR_ITEMS:
        sem1 = f"Curricular units 1st sem ({item})"
        sem2 = f"Curricular units 2nd sem ({item})"
        total = df[sem1] + df[sem2]

        if item == "grade":
            # each semester grade is between 0 and 20, so the sum is between 0 and 40
            normalized = total / 40.0
        else:
            # counts have no fixed maximum: min-max over the dataset
            span = total.max() - total.min()
            normalized = (total - total.min()) / span if span > 0 else total * 0.0

        df[f"Curricular units ({item})"] = 1 - normalized
        df = df.drop(columns=[sem1, sem2])

    return df

def application_mode_mapping_inline(df : pd.DataFrame) -> pd.DataFrame:
    # Dictionary mapping numeric codes to their corresponding description labels
    application_mode_mapping = {
        1: "1st phase - general contingent",
        2: "Ordinance No. 612/93",
        5: "1st phase - special contingent (Azores Island)",
        7: "Holders of other higher courses",
        10: "Ordinance No. 854-B/99",
        15: "International student (bachelor)",
        16: "1st phase - special contingent (Madeira Island)",
        17: "2nd phase - general contingent",
        18: "3rd phase - general contingent",
        26: "Ordinance No. 533-A/99, item b2) (Different Plan)",
        27: "Ordinance No. 533-A/99, item b3 (Other Institution)",
        39: "Over 23 years old",
        42: "Transfer",
        43: "Change of course",
        44: "Technological specialization diploma holders",
        51: "Change of institution/course",
        53: "Short cycle diploma holders",
        57: "Change of institution/course (International)"
    }

    df = df.copy()
    
    df['Application mode_label'] = df['Application mode'].map(application_mode_mapping)
    df_encoded = pd.get_dummies(df, columns=['Application mode_label'], prefix='App_mode', dtype=int)
    df = df_encoded.drop(columns=['Application mode'])
    
    return df

def course_mapping_inline(df : pd.DataFrame) -> pd.DataFrame:
    # Dictionary mapping numeric codes to their corresponding course names
    course_mapping = {
        33: "Biofuel Production Technologies",
        171: "Animation and Multimedia Design",
        8014: "Social Service (evening attendance)",
        9003: "Agronomy",
        9070: "Communication Design",
        9085: "Veterinary Nursing",
        9119: "Informatics Engineering",
        9130: "Equinculture",
        9147: "Management",
        9238: "Social Service",
        9254: "Tourism",
        9500: "Nursing",
        9556: "Oral Hygiene",
        9670: "Advertising and Marketing Management",
        9773: "Journalism and Communication",
        9853: "Basic Education",
        9991: "Management (evening attendance)"
    }

    df = df.copy()
    
    df['Course_label'] = df['Course'].map(course_mapping)
    df_encoded = pd.get_dummies(df, columns=['Course_label'], prefix='Course', dtype=int)
    df = df_encoded.drop(columns=['Course'])

    return df
    
def qualification_mapping_inline(df : pd.DataFrame) -> pd.DataFrame:
    # Dictionary mapping numeric codes to their corresponding previous qualification descriptions
    qualification_mapping = {
        1: "Secondary education",
        2: "Higher education - bachelor's degree",
        3: "Higher education - degree",
        4: "Higher education - master's",
        5: "Higher education - doctorate",
        6: "Frequency of higher education",
        9: "12th year of schooling - not completed",
        10: "11th year of schooling - not completed",
        12: "Other - 11th year of schooling",
        14: "10th year of schooling",
        15: "10th year of schooling - not completed",
        19: "Basic education 3rd cycle (9th/10th/11th year) or equiv.",
        38: "Basic education 2nd cycle (6th/7th/8th year) or equiv.",
        39: "Technological specialization course",
        40: "Higher education - degree (1st cycle)",
        42: "Professional higher technical course",
        43: "Higher education - master (2nd cycle)"
    }

    df = df.copy()

    df['Prev_qualification_label'] = df['Previous qualification'].map(qualification_mapping)
    df_encoded = pd.get_dummies(df, columns=['Prev_qualification_label'], prefix='Prev_qual', dtype=int)
    df = df_encoded.drop(columns=['Previous qualification'])

    return df

def nacionality_inline(df : pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df['Is_Portuguese'] = (df['Nacionality'] == 1).astype(int)
    df = df.drop(columns=['Nacionality'])

    return df

def preproc(df: pd.DataFrame) -> pd.DataFrame:
    """Turns the raw dataset into the standard format (features + 'target' column)."""
    df = df.copy()
    df = application_mode_mapping_inline(df)
    df = course_mapping_inline(df)
    df = qualification_mapping_inline(df)
    df = nacionality_inline(df)
    df = mother_qualification_inline(df)
    df = father_qualification_inline(df)
    df = mother_occupation_inline(df)
    df = father_occupation_inline(df)
    df = previous_qualification_inline(df)
    df = admission_grade_inline(df)
    df = curricular_units_inline(df)

    # 'Dropout' -> 1, 'Enrolled'/'Graduate' -> 0
    df["target"] = (df["Target"] == "Dropout").astype(int)
    return df.drop(columns=["Target"])


if __name__ == "__main__":
    from utils import save_clean_df
    save_clean_df(load(), NAME)
