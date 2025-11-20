exports.handler = async function(event, context) {
  try {
    const { urlTemplate, date } = event.queryStringParameters || {};
    
    if (!urlTemplate) {
      return {
        statusCode: 400,
        body: JSON.stringify({ error: 'urlTemplate parameter is required' })
      };
    }
    
    if (!date) {
      return {
        statusCode: 400,
        body: JSON.stringify({ error: 'date parameter is required' })
      };
    }
    
    // Validate date format (yyyy/mm/dd)
    const dateRegex = /^\d{4}\/\d{2}\/\d{2}$/;
    if (!dateRegex.test(date)) {
      return {
        statusCode: 400,
        body: JSON.stringify({ error: 'date must be in yyyy/mm/dd format' })
      };
    }
    
    const url = `https://montanastate.api.nutrislice.com${urlTemplate.replace('{year}/{month}/{day}', date)}`;
    const response = await fetch(url);
    const data = await response.json();
    
    return {
      statusCode: 200,
      body: JSON.stringify(data)
    };
  } catch (error) {
    return {
      statusCode: 500,
      body: JSON.stringify({ error: 'Failed to fetch station menu data' })
    };
  }
};
