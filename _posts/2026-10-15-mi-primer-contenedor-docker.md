---
layout: post
title: "Mi primer contenedor Docker"
date: 2026-10-15 19:00:00
categories: contenedores
tags: [docker, nginx]
image: docker.svg
author: Bosco Pérez Sañudo
imagen_alt: "Portada del post sobre Docker"
---
![{{ page.imagen_alt }}]({{ "/assets/img/" | append: page.image | relative_url }}) 
Levantamos un servidor Nginx dentro de un contenedor en un solo comando.
## Arrancar el contenedor
```bash
docker run -d --name web -p 8080:80 nginx
curl -I http://localhost:8080
```
## Cómo funciona
El contenedor ejecuta Nginx y publica su puerto 80 en el puerto 8080 del equipo anfitrión.