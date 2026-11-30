FROM node:22-alpine AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
RUN npm run build

FROM nginx:1.27-alpine AS runtime
ENV NGINX_ENVSUBST_FILTER=^REPLAY_
COPY nginx.conf /etc/nginx/templates/default.conf.template
COPY proxy_common.conf /etc/nginx/proxy_common.conf
COPY --from=build /app/out /usr/share/nginx/html
EXPOSE 80
