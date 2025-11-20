exports.handler = async function(event, context) {
  try {
    const response = await fetch('https://montanastate.api.nutrislice.com/menu/api/schools/');
    const data = await response.json();
    
    return {
      statusCode: 200,
      body: JSON.stringify(data)
    };
  } catch (error) {
    return {
      statusCode: 500,
      body: JSON.stringify({ error: 'Failed to fetch schools data' })
    };
  }
};