# actividad21-2A · Apuntes de IAW con Lagrange

Blog Jekyll con el tema **Lagrange** del ejercicio 2A de la Actividad 2.1, con la misma temática que el blog del ejercicio 1A: servidores web, contenedores y despliegue.

- **GitHub Pages (2A):** [https://vosko2049.github.io/actividad21-2A/](https://vosko2049.github.io/actividad21-2A/)
  El sitio se compila en local y el resultado se publica desde la carpeta `docs/` de la rama `main`; GitHub no compila nada. Para recompilar tras un cambio:

  ```bash
  bundle exec jekyll build
  git add docs
  git commit -m "Recompilar docs"
  git push
  ```

  En Settings → Pages la fuente debe ser **Deploy from a branch → `main` → `/docs`**.

- **AWS Amplify (2B):** la rama `main` se conecta a Amplify, que compila con `amplify.yml` usando `_config.yml` junto con `_config.aws.yml` (`baseurl` vacío, porque en Amplify el sitio vive en la raíz del dominio) y publica `_site`.
