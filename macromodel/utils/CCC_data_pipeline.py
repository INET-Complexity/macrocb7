import pandas as pd
import numpy as np

simple_hh_split = pd.DataFrame({'year':[*range(2025,2051)], 
                                'D': [0.6]*7+[1]*19,
                                'F': [0.4]*7+[0]*19}
                                ).set_index('year')

def residential_buildings_from_data(measure_path='dev/data/CCC_raw_data_measure_level.csv',
                                    rounding = 1):

    ccc_measure_data = pd.read_csv(measure_path, 
                                   encoding='latin1',
                                   usecols=['sector','subsector','measure_name', 'variable', 'year', 'value'])
    
    residential_buildings = (ccc_measure_data.loc[((ccc_measure_data['sector']=='Residential buildings') &
                                                  (ccc_measure_data['subsector']=='Heat in existing homes') &
                                                  (ccc_measure_data['measure_name'].isin(['Low carbon heat', 'Energy efficiency'])) &
                                                  (ccc_measure_data['variable']=='Cost: additional capital expenditure (unadjusted)'))]
                                .groupby(['year', 'measure_name']).sum('value')
                                .reset_index()
                                .pivot(index='year', columns='measure_name', values='value'))
    
    residential_buildings['total'] = residential_buildings['Energy efficiency'] + residential_buildings['Low carbon heat']
    residential_buildings['F'] = residential_buildings['Energy efficiency'] / residential_buildings['total']
    residential_buildings['D'] = residential_buildings['Low carbon heat'] / residential_buildings['total']

    residential_buildings.drop(['Energy efficiency', 'Low carbon heat', 'total'], axis=1, inplace=True)
    return residential_buildings.round(rounding)

def wide_energy(df):
    energy = df.loc[(df['variable'].str.startswith(('Energy: gross demand', 'Energy: final demand')))
                    & (df['SIC']!='Other')].copy()
    
    # Rename energy types
    energy['Energy'] = energy['variable'].replace({
        r"^Energy: (final|gross) demand bioenergy":'Other',
        r"^Energy: (final|gross) demand electricity":'electricity',
        r"^Energy: (final|gross) demand gas abated":'gas',
        r"^Energy: (final|gross) demand gas unabated":'gas',
        r"^Energy: (final|gross) demand gas":'gas',
        r"^Energy: (final|gross) demand hydrogen":'Other',
        r"^Energy: (final|gross) demand non-bio waste":'Other', 
        r"^Energy: (final|gross) demand oil":'fossil fuel',
        r"^Energy: (final|gross) demand solid fuel":'fossil fuel', 
        r"^Energy: (final|gross) demand SAF":'Other',
        r"^Energy: (final|gross) demand ammonia":'Other', 
        r"^Energy: (final|gross) demand methanol":'Other',
        r"^Energy: (final|gross) demand synmethanol":'Other',
        r"^Energy: (final|gross) demand total":'Other'},
        regex=True)
    
    # Aggregate by types & pivot to wide format
    energySIC = energy.groupby(['SIC', 'year', 'Energy','scenario']
                               ).sum('value').reset_index().pivot_table(
                                   index=['SIC', 'year', 'scenario'],
                                   columns="Energy",
                                   values="value")
    # Aggregate types into useful combos
    energySIC['fossil fuel + gas'] = energySIC['gas'] + energySIC['fossil fuel']
    energySIC['electricity + gas'] = energySIC['electricity'] + energySIC['gas']
    energySIC['total energy'] = energySIC['electricity'] + energySIC['gas'] + energySIC['fossil fuel']
    energySIC.drop('Other', axis=1, inplace=True)

    # Calculate ratio of Baseline & CB7 scenarios
    baseline = energySIC.xs('Baseline', level='scenario').replace(0,np.nan)
    cb7 = energySIC.xs('Balanced Pathway', level='scenario')
    baseline, cb7 = baseline.align(cb7)
    ratio = cb7 / baseline

    return ratio.reset_index()

def wide_costs(df, cost_col = 'Cost: additional capital expenditure annualised (adjusted)'):
    costs = df.loc[(df['variable']==cost_col)
                    & (df['SIC']!='Other')
                    & (df['scenario']=='Balanced Pathway')].copy()
    CAPEX = costs.groupby(['SIC', 'year', 'variable']).sum('value').reset_index().pivot(
        index=["SIC", "year"], 
        columns="variable", values="value"
        ).reset_index()
    CAPEX = CAPEX.rename(columns={cost_col:'CAPEX'})
    return CAPEX

def process_ccc(sector_path = 'dev/data/raw_data/CCC_sector', 
                subsector_path = 'dev/data/raw_data/CCC_subsector', 
                residential_buildings_split = simple_hh_split):

    ccc_sector = pd.read_csv(sector_path, 
                            encoding='latin1', 
                            usecols=["sector", "year", "variable", "scenario", "value"])
    ccc_sector['SIC'] = ccc_sector['sector'].replace({'Agriculture':'A01',
                                                      'Aviation':'H51',
                                                      'Electricity supply':'D',
                                                      'Engineered removals': 'Other',
                                                      'F-gases':'Other',
                                                      # 'Fuel supply':'Other',              # Dissagregated
                                                      # 'Industry':'Other',                 # Dissagregated
                                                      # 'Land use': 'C16',                  # Dissagregated
                                                      'Non-residential buildings':'Other',
                                                      # 'Residential buildings':'Other',    # Dissagregated
                                                      'Shipping': 'H50',
                                                      'Surface transport': 'H49',
                                                      'Waste':'E'})

    ccc_subsector = pd.read_csv(subsector_path, 
                                encoding='latin1', 
                                usecols=["sector", "subsector", "year", "variable", "scenario", "value"])

    industry_subsector = ccc_subsector.loc[ccc_subsector['sector']=='Industry'].copy()
    industry_subsector['SIC'] = industry_subsector['subsector'].replace({
        'Food and drink': 'C10T12',
        'Paper': 'C17',
        'Chemicals': 'C20',
        'Cement and lime': 'C23',
        'Glass and other minerals': 'C23',
        'Iron and steel': 'C24',
        'Non-ferrous metals': 'C24',
        'Non-road mobile machinery': 'C28',
        'Vehicles': 'C29',
        'Other industry':'Other',})

    fuel_subsector = ccc_subsector.loc[ccc_subsector['sector']=='Fuel supply'].copy()
    fuel_subsector['SIC'] = fuel_subsector['subsector'].replace({
        'Fossil fuel supply': 'C19',
        'Bioenergy supply': 'Other', 
        'Low-carbon hydrogen supply': 'Other',
        'Synthetic fuels': 'Other',})

    landuse_subsector = ccc_subsector.loc[ccc_subsector['sector']=='Land use'].copy()
    landuse_subsector['SIC'] = landuse_subsector['subsector'].replace({
        'Forestry':'C19',
        'Bioenergy crops': 'Other',
        'Cropland': 'Other',
        'Grassland': 'Other',
        'Other land use': 'Other',
        'Settlements': 'Other',
        'Wetland': 'Other'})

    CCC_sector_subsector = pd.concat([ccc_sector, industry_subsector, fuel_subsector, landuse_subsector])

    ################## FIRMS ###################

    firms_energy = wide_energy(CCC_sector_subsector.loc[
        ~CCC_sector_subsector['SIC'].isin(['Industry', 'Fuel Supply', 'Land use', 
                                           'Other', 'Residential buildings']),
        ['SIC', 'year', 'scenario', 'variable', 'value']])

    sector_costs = wide_costs(ccc_sector.loc[ccc_sector['SIC']!='Residential buildings']
                            ).pivot(index=['year'], columns='SIC', values='CAPEX')

    subsector_data = {'Industry': industry_subsector, 
                    'Fuel supply': fuel_subsector,
                    'Land use': landuse_subsector}

    for sector in subsector_data.keys():
        subsector_costs = wide_costs(subsector_data[sector],
                                cost_col='Cost: additional capital expenditure (unadjusted)'
                                ).pivot(index=['year'], columns='SIC', values='CAPEX')
        
        subsector_costs['Total'] = subsector_costs.sum(axis=1)
        for col in [col for col in subsector_costs.columns if col!='Total']:
            sector_costs[col] = sector_costs[sector] * subsector_costs[col] / subsector_costs['Total']
        sector_costs.drop(sector, axis=1, inplace=True)

    firms_CAPEX = sector_costs.reset_index().melt(id_vars='year',
                                            value_vars=sector_costs.columns, 
                                            var_name='SIC',
                                            value_name='CAPEX')

    ################ HOUSEHOLDS ################

    residential_buildings_split = pd.DataFrame({'year':[*range(2025,2051)], 
                                                'D': [0.6]*7+[1]*19,
                                                'F': [0.4]*7+[0]*19}).set_index('year')

    households = ccc_sector.loc[ccc_sector['SIC']=='Residential buildings'][
        ['year','variable','scenario','value']].set_index('year').merge(
            residential_buildings_split, on='year', how='left').reset_index()

    for col in residential_buildings_split.columns:
        households[col] = households['value'] * households[col]
    households.drop(['value'],axis=1,inplace=True)

    householdsSIC = households.melt(id_vars=['year','scenario','variable'], 
                                    value_vars = [*residential_buildings_split.columns], 
                                    var_name='SIC').reset_index()

    households_energy = wide_energy(householdsSIC)
    households_CAPEX = wide_costs(householdsSIC)

    return firms_CAPEX, firms_energy, households_CAPEX, households_energy