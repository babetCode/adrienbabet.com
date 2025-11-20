export const handler = async (event, context) => {
  const date = event.queryStringParameters.date || "2025-02-10";

  async function stationMenuFromTemplateLink(urlTemplate, date) {
    const slashed = date.replace(/-/g, "/");
    const url =
      "https://montanastate.api.nutrislice.com" +
      urlTemplate.replace("{year}/{month}/{day}", slashed);

    const fullMenu = await fetch(url).then((r) => r.json());
    return fullMenu;
  }

  async function getMenu(date) {
    const hallData = await fetch(
      "https://montanastate.api.nutrislice.com/menu/api/schools/"
    ).then((r) => r.json());

    const result = {};

    for (const hall of hallData) {
      const stations = {};

      for (const station of hall.active_menu_types) {
        const template = station.urls.full_menu_by_date_api_url_template;

        stations[station.name] = await stationMenuFromTemplateLink(
          template,
          date
        );
      }

      result[hall.name] = stations;
    }

    return result;
  }

  const menu = await getMenu(date);

  return {
    statusCode: 200,
    headers: {
      "Content-Type": "application/json",
      "Access-Control-Allow-Origin": "*", // allow browser access
    },
    body: JSON.stringify(menu),
  };
};
