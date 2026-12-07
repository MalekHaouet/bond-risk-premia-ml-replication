"""Plain-language model names and the colour palette shared by figures and the manuscript."""

NAMES = {
    'PCR (3 PC)': 'Principal components, 3 (PCR)',
    'PCR (5 PC)': 'Principal components, 5 (PCR)',
    'PCR (10 PC)': 'Principal components, 10 (PCR)',
    'PCR (8 PC) + fwd': 'Principal components (PCR)',
    'PCA as in Ludvigson-Ng': 'Ludvigson-Ng macro factors',
    'PLS (8 comp)': 'Partial least squares',
    'PLS (3 comp)': 'Partial least squares',
    'PCR-squared (3 PC)': 'Principal components, squared',
    'Ridge': 'Ridge regression',
    'Lasso': 'Lasso regression',
    'Elastic Net': 'Elastic net',
    'Gradient Boosted Tree': 'Gradient boosting',
    'Random Forest': 'Random forest',
    'Extreme Tree': 'Extremely randomised trees',
    'NN 1 Layer (3 nodes)': 'Network, 1 layer (3 nodes)',
    'NN 1 Layer (5 nodes)': 'Network, 1 layer (5 nodes)',
    'NN 2 Layer (3 nodes)': 'Network, 2 layers (3 nodes)',
    'NN 3 Layer (3 nodes)': 'Network, 3 layers (3 nodes)',
    'NN 1 Layer (32), fwd direct': 'Network 1 layer, yields added directly',
    'NN 2 Layer (32,16), fwd direct': 'Network 2 layers, yields added directly',
    'NN 3 Layer (32,16,8), fwd direct': 'Network 3 layers, yields added directly',
    'NN 1 Layer (32), fwd net': 'Network 1 layer, yield sub-network',
    'NN 2 Layer (32,16), fwd net': 'Network 2 layers, yield sub-network',
    'NN 1L Group Ensem, fwd net': 'Group ensemble, 1 layer',
    'NN 2L Group Ensem, fwd net': 'Group ensemble, 2 layers',
    'Slope only (f10 - y1)': 'Slope only (one regressor)',
}


def name(m):
    return NAMES.get(m, m)


# Palette (validated with the dataviz palette checker, light mode)
NAVY = '#17324D'      # headings and dark accents
US = '#1F5A96'        # US Treasury curve
EA_AAA = '#C8701E'    # euro AAA curve
EA_ALL = '#2A9D8F'    # euro all-ratings curve
GRAY = '#8C8C8C'
LIGHT = '#E4E8EE'
TXT = '#1E1E1E'
TXT2 = '#5A5A5A'
SEQ = ['#F4F7FB', '#D7E3F1', '#AFC7E3', '#7FA6D1', '#4F82BC', '#2A62A0', '#17447A', '#0E2E55']
