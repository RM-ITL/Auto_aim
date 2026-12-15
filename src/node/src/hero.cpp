#include "direct_app.hpp"

int main(int argc, char ** argv)
{
  return Application::run_direct_autoaim_main(
    argc, argv, "Hero", "hero_node", "src/config/hero.yaml");
}
