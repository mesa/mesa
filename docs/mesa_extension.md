# Mesa Extensions Overview

This contains an overview of Mesa Extensions. Mesa's extensibility is a key feature that allows users to enhance functionality, improve scalability, and foster innovation in agent-based modeling.


## Mesa-Geo 🌍

**Field:** Geographic Information Systems (GIS)

---
**Description:**
Mesa-Geo is an extension of the Mesa framework designed to facilitate working with geographic data in agent-based modeling. It introduces a **GeoSpace** to host **GeoAgents**, which are enhanced agents that include a `geometry` attribute ([a Shapely object](https://shapely.readthedocs.io/en/latest/manual.html)) and a `crs` attribute (Coordinate Reference System). These attributes enable the integration of geographic and spatial data into simulations. Geometries can be defined manually using Shapely or imported from various sources, such as vector data files (e.g., shapefiles), GeoJSON objects, or GeoPandas GeoDataFrames.

---
**Key Features:**
- **Spatial Reference Systems Support:** Mesa-Geo handles coordinate reference systems (CRS), which is essential for working with geographic data in various projections.
- **Geometric Operations Support:** Mesa-Geo utilizes Shapely, which provides robust tools for creating and manipulating geometric shapes like points, polygons, and lines.
- **Topological Operations Support:** Functions for analyzing spatial relationships between geometries.

---
**Author(s):** Wang Boyu

---
**Additional Resources:**
For more information, visit the official [Mesa-Geo repository](https://github.com/mesa/mesa-geo?tab=readme-ov-file).

---

## Mesa Examples 📊

**Description:**
Mesa Examples provide a collection of models and use cases demonstrating the features and capabilities of the Mesa framework for agent-based modeling. These examples include core and user-submitted models covering a variety of domains like grid spaces, networks, visualization, and GIS.

---

**Key Features:**
- **Core Examples:** Fully tested and updated models included directly with the Mesa framework.
- **User Examples:** Community-contributed models showcasing advanced and diverse use cases.
- **Extensive Coverage:** Examples for grid spaces, GIS integration, networks, visualization, and more.
- **Easy Access:** Available directly from the Mesa package or via installation from the repository.

---

**Author(s):** Contributions from the Mesa developer community.

---

**Examples Include:**
- **Grid Space:** Models like Bank Reserves, Conway’s Game of Life, and Forest Fire.
- **GIS:** GeoSchelling Models, Urban Growth, and Population Models.
- **Network:** Boltzmann Wealth Model and Ant System for the Traveling Salesman Problem.
- **Visualization:** Charting tools and grid displays.

---

**For More Information:**
For more Detail, Visit the [Mesa Examples Repository](https://github.com/mesa/mesa/tree/main/mesa/examples).

---

## **Mesa-Frames** 🚀

**Description:**
Mesa-Frames is a library for agent-based models with many simple agents. It has the same ideas as Mesa, such as a model, sets of agents, and a grid, but it stores each type of agent as one [Polars](https://docs.pola.rs/) DataFrame with a row per agent. It's a separate library: Mesa models, spaces, and visualizations don't work with it, so you rewrite a model to use it.

---

**Key Features:**
- **Vectorized Behavior:** You write behavior as operations on whole columns, instead of a `step()` for each agent.
- **Enhanced Performance:** Made for models with tens of thousands of agents or more, where most agents do the same thing at the same time. For a few thousand agents, Mesa is easier to write and often just as fast.

---

**Author(s):**
Developed and maintained by the Mesa development community.

---

**More Information:**
For installation and an example model, visit the [Mesa-Frames repository](https://github.com/mesa/mesa-frames).

---
