source "https://rubygems.org"
gemspec

# En Windows no hay base de datos de zonas horarias del sistema;
# sin estas gemas Jekyll falla al usar timezone: Europe/Madrid.
platforms :windows, :jruby do
  gem "tzinfo", ">= 1", "< 3"
  gem "tzinfo-data"
end
