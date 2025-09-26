import pandas as pd
from scipy.stats import chi2_contingency
import itertools

df_long = pd.read_csv('data/NKB_transformed_20240125_eng.csv')
df_long.columns



q_segment = ['Are you?', 'How old are you?','When did you move to Sweden?', 'Do you have kids?', 'What country were you born in? Below are the 15 most common countries of birth for those born abroad in Sweden, if you were born in another country, write this under "other".', 'Where in Sweden have you lived most of your time here? Below are the 10 cities with the most foreign born in Sweden. If you have lived in another city, write this city under "other".',] #
q_content = [ 
       'How many children do you have?', 'Were your children born in Sweden?',
       'Do you feel that your child/children get enough support in school? (1=no support, 2=some support, 3=good support, 4=very good support)',
       'How did you experience the quality of SFI and/or other education in Swedish? If you have not had any education in Swedish you can skip this question. (1= very bad, 2=bad, 3=good, 4= very good. )',
       'Do you have a job in Sweden today?',
       'Do you feel that you have received enough support to be able to get a job in Sweden? (1=no support, 2=some support, 3=good support, 4=very good support)',
       'How was your experience of finding your own accommodation when you came to Sweden? (1=very bad, 2=bad, 3=good, 4=very good)',
       'Do you feel like part of Swedish society?',
       'How would you describe how you were greeted when you first came to Sweden? (1=very bad, 2=bad, 3=good, 4=very good)',
       'Have you experienced any form of discrimination during your time in Sweden?',
       'Do you feel that you have received enough information about your rights and obligations in Sweden?',
       'Do you regularly socialize in your spare time with people who have an ethnically Swedish background?',
       'How have you experienced your time in Sweden, from the time you came here until today? (1=very bad, 2=bad, 3=good, 4=very good)',
       'Where do you feel that you have received the best support since you came to Sweden?',
       'Which authority / institution do you feel you received the best help from?',
       #'How could your integration into Swedish society have been improved? (Please describe your experiences in short)',
       'What do you feel is the best way for you to influence society?', 
       '_Based on which terms were you discriminated against?',
       '_What/which of the areas below do you feel that you would have needed more support or better information about being new in Sweden?'
       ]




question_analysis = {}

# 1. I need demography related questions

text_demography = 'The following text describes the demography of the respondents. \n'

for question in q_segment:
    
    temp_df = df_long.groupby([question])['respondent_id'].nunique().reset_index()
    temp_df['percent_of_total'] = (temp_df['respondent_id'] / temp_df['respondent_id'].sum()) * 100

    # Identifying the most and least common responses
    most_common = temp_df.loc[temp_df['percent_of_total'].idxmax()]
    least_common = temp_df.loc[temp_df['percent_of_total'].idxmin()]

    # Constructing a more narrative summary
    text = f"For the question '{question}', the survey had {len(temp_df)} different response options. \n"
    for index, row in temp_df.iterrows():
        response_option = row[question]
        respondent_count = row['respondent_id']
        percent_of_total = row['percent_of_total']
        if percent_of_total >= 5 and respondent_count > 30:
            text += f"'{response_option}' was chosen by {respondent_count} respondents, accounting for {percent_of_total:.2f}% of the total. "
    
    text += f"The most common response was '{most_common[question]}', selected by {most_common['percent_of_total']:.2f}% of participants. "
    text += f"On the other hand, '{least_common[question]}' was the least common, chosen by only {least_common['percent_of_total']:.2f}% of respondents."

    text_demography += text
    
question_analysis['Survey Demography'] = text_demography

# 2. I need separate pages for each content question. 
for question in q_content:

    ####  Distribution Start #####
    temp_df = df_long.groupby([question])['respondent_id'].nunique().reset_index()
    temp_df['percent_of_total'] = (temp_df['respondent_id'] / temp_df['respondent_id'].sum()) * 100

    # Identifying the most and least common responses
    most_common = temp_df.loc[temp_df['percent_of_total'].idxmax()]
    least_common = temp_df.loc[temp_df['percent_of_total'].idxmin()]

    # Constructing a more narrative summary
    text = f"This text presents the finding in regards to the question: '{question}' "
    text += f"For this question, the survey had {len(temp_df)} different response options. "
    for index, row in temp_df.iterrows():
        response_option = row[question]
        respondent_count = row['respondent_id']
        percent_of_total = row['percent_of_total']
        if percent_of_total >= 5 and respondent_count > 30:
            text += f"'{response_option}' was chosen by {respondent_count} respondents, accounting for {percent_of_total:.2f}% of the total. "
    
    text += f"The most common response was '{most_common[question]}', selected by {most_common['percent_of_total']:.2f}% of participants. "
    text += f"On the other hand, '{least_common[question]}' was the least common, chosen by only {least_common['percent_of_total']:.2f}% of respondents. \n\n "
    ####  Distribution End #####
    


    #### Checking for substantial statistical difference for single aggregations by segments ###############################

    for segment in q_segment:
        
        
        # Creating a contingency table
        contingency_table = df_long.groupby([question, segment])['respondent_id'].nunique().unstack(fill_value=0)

        # Performing the chi-square test
        chi2, p, dof, ex = chi2_contingency(contingency_table)

        if p < 0.05:
            text += f"Summary of Findings for the Significant Statistical Differences Between Groups based on grouping by: '{segment}'. \n"
            # Constructing Dataframe to showcase the survey results
            temp_df = df_long.groupby([question,segment])['respondent_id'].nunique().reset_index()
            temp_df['percent_of_total'] = (temp_df['respondent_id'] / temp_df['respondent_id'].sum()) * 100
            

            # Descriptive text
            summary_text = f"In the context of '{question}' when segmented by '{segment}', significant differences were observed. "
            for index, row in temp_df.iterrows():
                response_option = row[question]
                segment_option = row[segment]
                respondent_count = row['respondent_id']
                percent_of_total = row['percent_of_total']

                # Check if the respondent count is at least 25 and the percent of total is at least 5
                if respondent_count >= 30 and percent_of_total >= 5.0:
                    summary_text += f"For '{segment_option}', '{response_option}' was chosen by {respondent_count} respondents, making up {percent_of_total:.2f}% of the total. "


            
            # Calculating percentage differences
            percentage_differences = abs(contingency_table - ex) / ex * 100

            # Creating a mask for valid differences
            valid_mask = ex >= 30
            valid_differences = percentage_differences[valid_mask]

            # Calculating mean and max of valid differences
            mean_difference = valid_differences.stack().mean() if not valid_differences.empty else 'N/A'
            max_difference = valid_differences.stack().max() if not valid_differences.empty else 'N/A'

            # Storing results in a dictionary
            result_dict = {
                'segment': segment,
                'content': question,
                'chi2': chi2,
                'p_value': p,
                'mean_difference': mean_difference,
                'max_difference': max_difference,
                'summary_text' : summary_text
            }
            
            if result_dict['mean_difference'] != 'N/A':
            # Constructing a clear, linguistically improved summary for each result
                
                text += (
                    #f"Summary of Findings for the Question: '{result_dict['content']}'\n"
                    f"Segmented by: '{result_dict['segment']}'\n"
                    f"Statistical Analysis Method: Chi-Square Test\n"
                    f"Chi-Square Statistic: {result_dict['chi2']:.2f}, P-value: {result_dict['p_value']:.2e}\n"
                    f"Conclusion: The analysis reveals a statistically significant difference between the segments.\n"
                    f"Mean Percentage Difference: {result_dict['mean_difference']}% (excluding expected frequencies < 30).\n"
                    f"Maximum Percentage Difference: {result_dict['max_difference']}%.\n"
                    f"Analysis Details: {result_dict['summary_text']}\n\n"
                )

    

    # Generate all possible pairs of segments
    segment_pairs = itertools.combinations(q_segment, 2)

    for segment_pair in segment_pairs:
        
        # Unpack the segment pair
        segment1, segment2 = segment_pair

        # Creating a contingency table for each segment pair and content combination
        contingency_table = df_long.groupby([segment1, segment2, question])['respondent_id'].nunique().unstack(fill_value=0)

        # Performing the chi-square test
        chi2, p, dof, ex = chi2_contingency(contingency_table)

        if p < 0.05:
                
            # Calculating percentage differences
            percentage_differences = abs(contingency_table - ex) / ex * 100

            # Creating a mask for valid differences
            valid_mask = ex >= 30
            valid_differences = percentage_differences[valid_mask]

            # Calculating mean and max of valid differences
            mean_difference = valid_differences.stack().mean() if not valid_differences.empty else 'N/A'
            max_difference = valid_differences.stack().max() if not valid_differences.empty else 'N/A'

            # Storing results in a dictionary
            result_dict = {
                'segment1': segment1,
                'segment2': segment2,
                'content': question,
                'chi2': chi2,
                'p_value': p,
                'mean_difference': mean_difference,
                'max_difference': max_difference
            }

            if result_dict['mean_difference'] != 'N/A':
                # Constructing a linguistically structured summary for each result
                text += (
                    f"\nSummary of Findings for the Question: '{result_dict['content']}'\n"
                    f"Segmented by: '{result_dict['segment1']}' and '{result_dict['segment2']}'\n"
                    f"Statistical Analysis Method: Chi-Square Test\n"
                    f"Chi-Square Statistic: {result_dict['chi2']:.2f}, P-value: {result_dict['p_value']:.2e}\n"
                    f"Conclusion: The analysis indicates a statistically significant difference between the segments.\n"
                    f"Mean Percentage Difference: {result_dict['mean_difference']}% (excluding expected frequencies < 30).\n"
                    f"Maximum Percentage Difference: {result_dict['max_difference']}%.\n"
                    f"For detailed overview of population proportions aggregated by segmentation points consult the Dashboard. \n\n"
                )
                
        # Store the concatenated text in the dictionary under the corresponding question
        question_analysis[question] = text