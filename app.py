import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from scipy.optimize import minimize_scalar

st.set_page_config(
    page_title="Insurance Revenue Forecasting",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
/* Increase sidebar font size */
.css-1d391kg p {
    font-size: 1.1rem;
}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Loads, renames columns, and preprocesses the insurance dataset."""
    df = pd.read_csv("insurance_dataset.csv")
    column_mapping = {
        'Total_Revenue_millions_USD': 'Total_Revenue',
        'Total_Expenses_millions_USD': 'Total_Expenses',
        'Total_Claims_millions_USD': 'Total_Claims',
        'Premiums_Collected_millions_USD': 'Premiums_Collected'
    }
    df.rename(columns=column_mapping, inplace=True)
    df = df.sort_values(by=['Country', 'Company', 'Year'])
    df['GDP_Growth_Rate_Lag1'] = df.groupby(['Country', 'Company'])['GDP_Growth_Rate'].shift(1)
    df['Inflation_Rate_Lag1'] = df.groupby(['Country', 'Company'])['Inflation_Rate'].shift(1)
    df.dropna(inplace=True)
    return df

@st.cache_resource
def load_model():
    """Loads the pre-trained model pipeline."""
    pipeline = joblib.load("break_even_model_pipeline.pkl")
    return pipeline

df = load_data()
final_model_pipeline = load_model()
features = [
    'No_of_Customers', 'Premiums_Collected',
    'Policyholder_Churn_Rate', 'GDP_Growth_Rate',
    'Inflation_Rate', 'Corporate_Tax_Rate',
    'GDP_Growth_Rate_Lag1', 'Inflation_Rate_Lag1',
    'Country', 'Company'
]

st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Home", "Break-Even Forecasting", "Premium Pricing Optimization", "Stress Test Simulations"])

if page == "Home":
    st.title("Break-Even Revenue Forecasting & Dynamic Risk Analysis for Multi-National Insurance Companies")
    st.markdown("### Using Ensemble Machine Learning Techniques")
    st.write("""
        This application provides tools for insurance companies to forecast their break-even revenue, optimize premium pricing, and simulate various economic stress scenarios.
        Navigate through the different pages using the sidebar to explore the functionalities.
    """)

    st.header("Covered Companies and Countries")
    
    for country in df['Country'].unique():
        with st.expander(f"**{country}**"):
            companies_in_country = df[df['Country'] == country]['Company'].unique()
            for company in companies_in_country:
                st.markdown(f"- {company}")


elif page == "Break-Even Forecasting":
    st.title("Break-Even Revenue Forecasting for Next Year")
    
    col1, col2 = st.columns(2)
    with col1:
        country = st.selectbox("Select Country", df['Country'].unique(), key="forecast_country")
    with col2:
        company_list = df[df['Country'] == country]['Company'].unique()
        company = st.selectbox("Select Company", company_list, key="forecast_company")

    # Get the latest data for the selected company as a baseline for the next-year forecast
    latest_data = df[(df['Company'] == company) & (df['Country'] == country)].sort_values('Year', ascending=False).iloc[0]

    with st.form("forecasting_form"):
        st.subheader("Adjust Features for Next Year's Forecast")
        st.write(f"Showing base values from the latest available year ({int(latest_data['Year'])}) for {company}.")
        
        col3, col4 = st.columns(2)
        with col3:
            # Pre-fill inputs with the latest available data for the selected company
            no_of_customers = st.number_input("Number of Customers", min_value=0, step=1, value=int(latest_data['No_of_Customers']))
            premiums_collected = st.number_input("Premiums Collected (Millions USD)", value=float(latest_data['Premiums_Collected']))
            policyholder_churn_rate = st.slider("Policyholder Churn Rate (%)", 0.0, 30.0, float(latest_data['Policyholder_Churn_Rate']))
        with col4:
            corporate_tax_rate = st.slider("Corporate Tax Rate (%)", 0.0, 60.0, float(latest_data['Corporate_Tax_Rate']))
            gdp_growth_rate = st.slider("GDP Growth Rate (%)", -10.0, 15.0, float(latest_data['GDP_Growth_Rate']))
            inflation_rate = st.slider("Inflation Rate (%)", -5.0, 20.0, float(latest_data['Inflation_Rate']))
            
        submit_button = st.form_submit_button(label="Forecast Break-Even Revenue for Next Year")

    if submit_button:
        input_data = pd.DataFrame({
            'No_of_Customers': [no_of_customers],
            'Premiums_Collected': [premiums_collected],
            'Policyholder_Churn_Rate': [policyholder_churn_rate],
            'GDP_Growth_Rate': [gdp_growth_rate],
            'Inflation_Rate': [inflation_rate],
            'Corporate_Tax_Rate': [corporate_tax_rate],
            # Use the latest actuals for the lag features as a proxy for the 'current' year
            'GDP_Growth_Rate_Lag1': [float(latest_data['GDP_Growth_Rate'])], 
            'Inflation_Rate_Lag1': [float(latest_data['Inflation_Rate'])],
            'Country': [country],
            'Company': [company]
        })

        prediction = final_model_pipeline.predict(input_data)[0]
        st.success(f"**Predicted Break-Even Revenue for {company} in {country}:** `${prediction:,.2f}` Million USD")

elif page == "Premium Pricing Optimization":
    st.title("Premium Pricing Optimization")

    col1, col2 = st.columns(2)
    with col1:
        country_optim = st.selectbox("Select Country", df['Country'].unique(), key="country_optim")
    with col2:
        company_list_optim = df[df['Country'] == country_optim]['Company'].unique()
        company_example = st.selectbox("Select Company for Optimization", company_list_optim)

    target_profit_example = st.number_input("Target Net Profit (Millions USD)", value=15000)

    forecast_df = df[df['Year'] == df['Year'].max()].copy()
    
    def find_optimal_premiums(target_profit, base_scenario_df, company_name, model, features):
        company_data = base_scenario_df[base_scenario_df['Company'] == company_name].copy()
        if company_data.empty: return None

        def objective_function(current_premiums):
            scenario = company_data.copy()
            other_revenue = scenario['Total_Revenue'].iloc[0] - scenario['Premiums_Collected'].iloc[0]
            scenario['Premiums_Collected'] = current_premiums
            scenario['Total_Revenue'] = current_premiums + other_revenue
            predicted_break_even = model.predict(scenario[features])[0]
            predicted_net_profit = scenario['Total_Revenue'].iloc[0] - predicted_break_even
            return abs(predicted_net_profit - target_profit)

        result = minimize_scalar(objective_function, bounds=(0, 1_000_000), method='bounded')
        return result.x

    if st.button("Optimize Premiums"):
        optimized_premiums = find_optimal_premiums(
            target_profit=target_profit_example,
            base_scenario_df=forecast_df,
            company_name=company_example,
            model=final_model_pipeline,
            features=features
        )

        if optimized_premiums is not None:
            st.metric(
                label=f"Required Premiums for {company_example} to achieve ${target_profit_example:,.2f}M Profit",
                value=f"${optimized_premiums:,.2f}M"
            )
        else:
            st.error("Could not perform optimization because the company was not found.")

elif page == "Stress Test Simulations":
    st.title("Dynamic Stress Test Simulations")

    forecast_df = df[df['Year'] == df['Year'].max()].copy()
    forecast_df['Year'] = forecast_df['Year'] + 1
    forecast_df['No_of_Customers'] *= 1.02
    forecast_df['Premiums_Collected'] *= 1.03
    forecast_df['GDP_Growth_Rate'] = 2.5
    forecast_df['Inflation_Rate'] = 3.0
    forecast_df['Policyholder_Churn_Rate'] *= 0.98
    df_prev_year_base = df[df['Year'] == df['Year'].max()].set_index(['Country', 'Company'])
    forecast_df = forecast_df.set_index(['Country', 'Company'])
    forecast_df['GDP_Growth_Rate_Lag1'] = df_prev_year_base['GDP_Growth_Rate']
    forecast_df['Inflation_Rate_Lag1'] = df_prev_year_base['Inflation_Rate']
    forecast_df.reset_index(inplace=True)

    base_predictions = final_model_pipeline.predict(forecast_df[features])
    scenario_results = forecast_df[['Company', 'Country']].copy()
    scenario_results['Normal_Conditions'] = base_predictions

    st.subheader("Create a Custom Stress Scenario")
    col_stress1, col_stress2 = st.columns(2)
    with col_stress1:
        gdp_stress = st.slider("Stressed GDP Growth Rate (%)", -10.0, 15.0, -2.0)
        inflation_stress = st.slider("Stressed Inflation Rate (%)", -5.0, 20.0, 6.0)
        churn_stress = st.slider("Stressed Policyholder Churn Rate (%)", 0.0, 30.0, 15.0)
    with col_stress2:
        premium_change_stress = st.slider("Stressed Premiums Collected (% Change)", -50, 100, 15)
        tax_rate_stress = st.slider("Stressed Corporate Tax Rate (%)", 0.0, 60.0, 40.0)

    custom_df = forecast_df.copy()
    custom_df['GDP_Growth_Rate'] = gdp_stress
    custom_df['Inflation_Rate'] = inflation_stress
    custom_df['Policyholder_Churn_Rate'] = churn_stress
    custom_df['Premiums_Collected'] *= (1 + premium_change_stress / 100)
    custom_df['Corporate_Tax_Rate'] = tax_rate_stress
    
    custom_predictions = final_model_pipeline.predict(custom_df[features])
    scenario_results['Custom_Stress_Scenario'] = custom_predictions

    scenario_results_melted = scenario_results.melt(
        id_vars=['Company', 'Country'],
        value_vars=['Normal_Conditions', 'Custom_Stress_Scenario'],
        var_name='Scenario',
        value_name='Predicted_Break_Even_Revenue_MUSD'
    )
    
    st.markdown("---") # Visual separator
    
    country_to_show = st.selectbox("Select a Country to View Stress Test Results", df['Country'].unique())
    
    country_data = scenario_results_melted[scenario_results_melted['Country'] == country_to_show]
    
    fig = px.bar(
        country_data,
        x='Company',
        y='Predicted_Break_Even_Revenue_MUSD',
        color='Scenario',
        barmode='group',
        title=f'Break-Even Revenue in {country_to_show} Under Different Scenarios'
    )
    
    fig.update_layout(xaxis_title=None, legend_title_text='Scenario')
    
    st.plotly_chart(fig, use_container_width=True)